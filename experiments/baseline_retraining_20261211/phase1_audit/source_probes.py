"""Synthetic CPU source audit only: no datasets, checkpoints, optimizer or Test."""
from pathlib import Path
import sys,json,hashlib,copy
from types import SimpleNamespace
import torch
import torch.nn.functional as F

ROOT=Path('/data2/yb/paper/lyx-msa/CMERC')
sys.path.insert(0,str(ROOT))
from downstream_v2 import cmerc_adapter
from downstream_v2.objectives import classification_loss
from audio_visual_reconstruction.downstream import MatchedAvailabilityAdapter

def norm(value):
    return None if value is None else float(value.norm())

def run():
    torch.set_num_threads(1);torch.manual_seed(20261211)
    report={'mode':'synthetic_cpu_audit','dataset_arrays_opened':False,'checkpoint_files_loaded':False,
            'optimizer_steps':0,'test_labels_read':False,'test_forwards':0,'torch':str(torch.__version__)}
    # Actual LYX loss callable, using a trainable synthetic hidden classifier.
    real=torch.tensor([[1,1,1,1],[1,1,0,0]],dtype=torch.bool)
    labels=torch.tensor([[0,1,2,3],[4,5,-1,-1]])
    hidden=torch.randn(6,12,dtype=torch.float64,requires_grad=True)
    wanted=torch.full((6,6),-.4,dtype=torch.float64)
    targets=labels[real]
    for i,y in enumerate(targets):wanted[i,int(y) if i%2==0 else (int(y)+1)%6]=2.
    scores=hidden[:,:6]+wanted-hidden[:,:6].detach()
    logits=torch.zeros(2,4,6,dtype=torch.float64);logits[real]=scores
    masks={'text':real.clone(),'audio':real.clone(),'visual':real.clone()}
    masks['audio'][0,1]=False;masks['visual'][1,0]=False
    batch={'umask':real,'label_mask':real,'labels':labels,'modality_valid':masks}
    views={}
    for j,name in enumerate(cmerc_adapter.VIEW_NAMES):
        altered=scores.detach().clone()
        for i,y in enumerate(targets):altered[i,y]+=(-4. if i in (0,4) else .8)+j*.05
        view=torch.zeros_like(logits);view[real]=altered
        views[name]=view.requires_grad_(True)
    model=SimpleNamespace(dataset='IEMOCAP',v2_coefficients={'rank':.005,'modal':.05,'context':.05})
    terms=cmerc_adapter.training_loss(model,batch,{'logits':logits,'hidden':hidden},views=views)
    gradients={k:torch.autograd.grad(v,hidden,retain_graph=True,allow_unused=True)[0] for k,v in terms.items()}
    assert all(torch.isfinite(v) for v in terms.values())
    assert all(g is not None and torch.isfinite(g).all() and g.norm()>0 for g in gradients.values())
    detached=torch.autograd.grad(terms['loss'],tuple(views.values()),retain_graph=True,allow_unused=True)
    assert all(v is None for v in detached)
    gap=cmerc_adapter._differences(batch,logits,views)
    cc=float(sum(g.sum() for g,_,_ in gap));n_allowed=[int(allowed.sum()) for _,_,allowed in gap]
    repeat=float(sum(g.repeat(2,1).sum() for g,_,_ in gap))
    assert abs(repeat-2*cc)<1e-10
    report['auxiliary']={'raw_terms':{k:float(v.detach()) for k,v in terms.items()},
        'hidden_gradient_norms':{k:norm(v) for k,v in gradients.items()},
        'weighted_gradient_norms':{'rank':norm(gradients['rank']*.005),'modal':norm(gradients['modal_contrast']*.05),'context':norm(gradients['context_contrast']*.05)},
        'view_gradients_are_none':True,'eligible_per_view':n_allowed,
        'rank_original':cc,'rank_duplicate':repeat,'rank_is_unnormalized_sum':True}
    # Inherited <= comparison chooses the nonzero subgradient at equality.
    equal_views={name:logits.detach().clone() for name in cmerc_adapter.VIEW_NAMES}
    at_equal=sum(g.sum() for g,_,_ in cmerc_adapter._differences(batch,logits,equal_views))
    equal_gradient=torch.autograd.grad(at_equal,hidden,retain_graph=True)[0]
    assert float(at_equal.detach())==0. and equal_gradient.norm()>0
    report['rank_equality']={'raw_loss':float(at_equal.detach()),'hidden_gradient_norm':norm(equal_gradient),'comparison':'changed >= base; inherited official <= branch convention'}
    # Contrast labels with no usable positive/negative distinction.
    corners={}
    for name,y in [('single',torch.tensor([0])),('two_different',torch.tensor([0,1])),('all_same',torch.tensor([1,1,1,1])),('balanced',torch.tensor([0,0,1,1]))]:
        h=torch.randn(len(y),8,dtype=torch.float64,requires_grad=True)
        value=cmerc_adapter._contrastive(h,y)
        grad=torch.autograd.grad(value,h)[0]
        assert torch.isfinite(value) and torch.isfinite(grad).all()
        corners[name]={'loss':float(value.detach()),'gradient_norm':norm(grad)}
    report['contrastive_corners']=corners
    focal=[]
    for gap_value in (0.,2.,5.,10.):
        z=torch.zeros(1,1,7,dtype=torch.float64);z[0,0,0]=gap_value;z.requires_grad_(True)
        target=torch.tensor([[0]]);mask=torch.ones((1,1),dtype=torch.bool)
        released=classification_loss(z,target,mask,'MELD')
        logpt=F.log_softmax(z,dim=-1)[0,0,0];standard=-(1-logpt.exp()).pow(2.5)*logpt
        g=torch.autograd.grad(released,z,retain_graph=True)[0][0,0,0]
        gs=torch.autograd.grad(standard,z)[0][0,0,0]
        focal.append({'true_logit_gap':gap_value,'p_true':float(logpt.exp().detach()),'released_loss':float(released.detach()),'standard_focal':float(standard.detach()),'released_true_logit_gradient':float(g),'standard_true_logit_gradient':float(gs)})
    assert focal[-1]['released_true_logit_gradient']>0 and focal[-1]['standard_true_logit_gradient']<0
    report['MELD_focal_comparison']=focal
    # Exact actual forward adapter on synthetic, all-observed IEMOCAP inputs.
    torch.manual_seed(20261211)
    adapter=MatchedAvailabilityAdapter('m3net',False)
    net=adapter.build_model('IEMOCAP',{'visual':342,'dropout':.5,'num_L':3,'num_K':4}).cpu().eval()
    text=tuple(torch.randn(3,1,1024) for _ in range(4));audio=torch.randn(3,1,1582);visual=torch.randn(3,1,342)
    def fixture(t):
        pad=lambda v:torch.cat((v,v.new_zeros((t-3,*v.shape[1:]))))
        umask=torch.arange(t)[None,:]<3;q=torch.zeros(t,1,2);q[:3,0,0]=1.
        return {'umask':umask,'qmask':q,'text_layers':tuple(map(pad,text)),
                'audio':pad(audio),'visual':pad(visual),'modality_valid':{m:umask for m in cmerc_adapter.MODALITIES}}
    with torch.no_grad():
        q3=adapter.forward_batch(net,fixture(3))['logits'][0,:3]
        q7=adapter.forward_batch(net,fixture(7))['logits'][0,:3]
    difference=float((q3-q7).abs().max());assert difference>1e-7
    # Actual text BN layer behavior in train mode, isolated from GRU/graph.
    bn3=copy.deepcopy(net.normBNa).train();bn7=copy.deepcopy(net.normBNa).train()
    a=bn3(text[0][:,0]);b=bn7(fixture(7)['text_layers'][0][:,0])[:3]
    bndiff=float((a-b).abs().max());assert bndiff>1e-7
    report['padding']={'actual_forward':'audio_visual_reconstruction.downstream.MatchedAvailabilityAdapter',
        'checkpoint_loaded':False,'synthetic_real_rows':3,'padded_axis_lengths':[3,7],
        'eval_logits_max_abs_difference':difference,'train_BN_valid_output_max_abs_difference':bndiff,
        'normalization_running_mean_max_abs_difference':float((bn3.running_mean-bn7.running_mean).abs().max()),
        'explanation':'Full rectangular text BN and unpacked bidirectional GRU inherit padding/batch-context sensitivity.'}
    # All missing A/V must have zero gradient despite nonzero/NaN payload.
    realbatch=fixture(3);bad={**realbatch,'audio':realbatch['audio'].clone().requires_grad_(True),'visual':torch.full_like(realbatch['visual'],float('nan')).requires_grad_(True),
        'modality_valid':{**realbatch['modality_valid'],'visual':torch.zeros((1,3),dtype=torch.bool)}}
    output=adapter.forward_batch(net,bad)['logits'];assert torch.isfinite(output).all()
    visual_grad=torch.autograd.grad(output.square().sum(),bad['visual'],allow_unused=True)[0]
    assert visual_grad is None or torch.equal(visual_grad,torch.zeros_like(visual_grad))
    report['missing_visual_nan_probe']={'finite_logits':True,'input_gradient':None if visual_grad is None else float(visual_grad.abs().max()),'mask_preserved':True}
    structures={}
    for dataset in ('IEMOCAP','MELD'):
        models={}
        for name in ('m3net','cmerc'):
            torch.manual_seed(20261211)
            models[name]=MatchedAvailabilityAdapter(name,False).build_model(dataset,{'visual':342,'dropout':.5 if dataset=='IEMOCAP' else .4,'num_L':3,'num_K':4 if dataset=='IEMOCAP' else 3}).cpu()
        first,second=(m.state_dict() for m in models.values())
        shapes_first={k:list(v.shape) for k,v in first.items()};shapes_second={k:list(v.shape) for k,v in second.items()}
        equal=shapes_first==shapes_second
        max_difference=max(float((first[k]-second[k]).abs().max()) for k in first if first[k].numel()) if equal else None
        structures[dataset]={'parameter_counts':{k:sum(p.numel() for p in m.parameters()) for k,m in models.items()},'state_dictionary_shapes_equal':equal,'same_seed_initial_state_max_difference':max_difference,'modules':{'text_gru_layers':models['m3net'].gru_l.num_layers,'text_gru_bidirectional':models['m3net'].gru_l.bidirectional,'text_gru_dropout':models['m3net'].gru_l.dropout,'classifier_input':models['m3net'].smax_fc.in_features,'audio_projection_input':models['m3net'].linear_a.in_features,'visual_projection_input':models['m3net'].linear_v.in_features}}
        assert equal and max_difference==0.
    report['shared_architecture']=structures
    return report

if __name__=='__main__':
    report=run();destination=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('SOURCE_PROBES.json')
    if destination.exists():
        raise FileExistsError('Use a new receipt path; preserve existing audit evidence')
    destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))
