"""Prepare private confirmation-only blind materials; never invent human evidence."""

import csv
from hashlib import sha256
from html import escape
import json
import math
from numbers import Integral
from pathlib import Path
import secrets
import zipfile

import numpy as np

from .assets import SPLITS, dialogue_group, file_sha, row_key

STRATA = ('newly_accepted', 'originally_accepted', 'still_rejected')
ANCHORS = (.1, .5, .9)
REVIEW = 'PENDING_HUMAN_REVIEW'
ANSWER_FIELDS = ('reviewer_identifier', 'reviewed_at_utc', 'listened_in_real_time',
    'target_visible_1', 'target_speaking_1', 'box_x1_1', 'box_y1_1', 'box_x2_1', 'box_y2_1',
    'target_visible_2', 'target_speaking_2', 'box_x1_2', 'box_y1_2', 'box_x2_2', 'box_y2_2',
    'target_visible_3', 'target_speaking_3', 'box_x1_3', 'box_y1_3', 'box_x2_3', 'box_y2_3',
    'overall_label', 'track_switch_present', 'uncertainty_notes')
REGION_ANSWER_FIELDS = ('reviewer_identifier', 'reviewed_at_utc', 'matches_target_role',
                       'target_audibly_speaking', 'track_switch_present', 'overall_label', 'uncertainty_notes')


def wilson95(successes, n):
    """Wilson interval for actual independent human observations; n=0 is unavailable.

    This utility does not turn balanced strata or overlapping Dialogue samples
    into a population estimate. Such estimation requires the sampling design.
    """
    if (isinstance(successes, bool) or isinstance(n, bool) or not isinstance(successes, Integral)
            or not isinstance(n, Integral) or n < 0 or not 0 <= successes <= n):
        raise ValueError('Require integer human successes and denominator with 0 <= successes <= n')
    if not n:
        return None
    z = 1.959963984540054
    p, z2 = successes / n, z * z
    center = (p + z2 / (2 * n)) / (1 + z2 / n)
    radius = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0., center - radius), min(1., center + radius)


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sample_cases(assets, records, protocol):
    """Hash-select rows, with no Dialogue reused across any stratum in a split."""
    spec = protocol['blind_review']
    if (set(assets['rows']) != set(SPLITS) or set(records) != set(SPLITS)
            or spec['split'] != 'confirmation_dialogues_only' or spec['reviewers_required'] != 2
            or tuple(spec['strata']) != STRATA or not spec['maximum_one_case_per_dialogue_per_stratum']):
        raise ValueError('Expected the frozen two-reviewer Train/Validation confirmation design')
    target = spec['target_per_split_per_stratum']
    if type(target) is not int or not 1 <= target <= 30:
        raise ValueError('Blind sample targets must be integers between one and thirty')
    chosen, counts = [], {}
    for split in SPLITS:
        rows = assets['rows'][split]
        raw_mask = np.asarray(assets['baseline'][split]['v0_valid'])
        if raw_mask.shape != (len(rows),) or raw_mask.dtype != np.bool_:
            raise ValueError('Expected an aligned frozen Boolean V0 mask')
        lookup = {}
        for case in records[split]:
            key = row_key(case)
            if case.get('split') != split or key in lookup:
                raise ValueError('Forbidden split or duplicated case identity')
            lookup[key] = case
        if len({row_key(r) for r in rows}) != len(rows) or set(lookup) != {row_key(r) for r in rows}:
            raise ValueError('Review records must cover the complete approved Canonical row roster')
        buckets = {stratum: [] for stratum in STRATA}
        for row, old in zip(rows, raw_mask, strict=True):
            key = row_key(row)
            case = lookup[key]
            if row['split'] != split or case.get('video_sha256') != row['video_sha256']:
                raise ValueError('Case media identity differs from the approved Train/Validation asset')
            if 'original_valid' in case and bool(case['original_valid']) != bool(old):
                raise ValueError('Case original acceptance differs from frozen V0')
            group = dialogue_group(split, row['dialogue_id'], seed=protocol['group_seed'])
            if case.get('group', group) != group:
                raise ValueError('Case Dialogue group differs from the frozen independent split')
            accepted = case.get('methods', {}).get('combined', {}).get('accepted')
            if not isinstance(accepted, (bool, np.bool_)):
                raise ValueError('Complete Boolean combined acceptance is required for blind strata')
            if group != 'confirmation':
                continue
            membership = {'newly_accepted': not old and accepted,
                          'originally_accepted': bool(old), 'still_rejected': not accepted}
            for stratum in STRATA:
                if membership[stratum]:
                    buckets[stratum].append({'split': split, 'stratum': stratum, 'key': key,
                        'row': row, 'case': case, 'sample_hash': _digest([spec['seed'], split, stratum, key])})
        counts[split] = {}
        used = set()
        # Allocate rare strata first. Within each stratum use only the frozen
        # outcome-blind hash; no media, identity similarity or ASD magnitude rank.
        order = sorted(STRATA, key=lambda s: (len({r['key'][0] for r in buckets[s]}), STRATA.index(s)))
        for stratum in order:
            candidates = sorted(buckets[stratum], key=lambda r: (r['sample_hash'], r['key']))
            selected = []
            for candidate in candidates:
                dialogue = candidate['key'][0]
                if dialogue in used:
                    continue
                selected.append(candidate)
                used.add(dialogue)
                if len(selected) == target:
                    break
            chosen.extend(selected)
            counts[split][stratum] = {'target_cases': target, 'available_cases': len(candidates),
                'available_dialogues': len({r['key'][0] for r in candidates}),
                'selected_cases': len(selected), 'selected_dialogues': len(selected),
                'shortfall': target - len(selected),
                'shortfall_policy': 'Do not reuse a Dialogue across strata or substitute development cases'}
    return chosen, counts


def read_gray_sample(reference, maximum=3):
    """Stream only requested grayscale rows; never materialize a chunk's gray array.

    Deflate streams may decompress a skipped prefix internally, but only selected
    64x64 rows are retained in memory. No archive is fully extracted to disk.
    """
    start, stop = int(reference['start']), int(reference['stop'])
    if maximum < 1:
        raise ValueError('Need at least one crop when a reference exists')
    with zipfile.ZipFile(reference['path']) as archive, archive.open('gray.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError('Unsupported frozen grayscale NPY format')
        if fortran or len(shape) != 3 or shape[1:] != (64, 64) or dtype != np.uint8 or not 0 <= start <= stop <= shape[0]:
            raise ValueError('Invalid lazy grayscale archive layout or row offsets')
        if start == stop:
            return np.empty((0, 64, 64), dtype=np.uint8)
        indices = np.unique(np.linspace(start, stop - 1, min(maximum, stop - start), dtype=int))
        origin = stream.tell()
        values = []
        for index in indices:
            stream.seek(origin + int(index) * 64 * 64)
            raw = stream.read(64 * 64)
            if len(raw) != 64 * 64:
                raise ValueError('Truncated frozen grayscale archive')
            values.append(np.frombuffer(raw, dtype=np.uint8).reshape(64, 64).copy())
        return np.stack(values)


def _decode_frames(assets, row, protocol):
    """Reuse authenticated frozen FFmpeg definitions without creating a detector."""
    if row['split'] not in SPLITS:
        raise ValueError('Review decoding is restricted to Train/Validation')
    import imageio_ffmpeg
    from .frontend import frozen_video_utilities
    config = json.loads(Path(assets['paths']['video_config']).read_text())
    matcher = json.loads(Path(assets['paths']['matcher_protocol']).read_text())
    source = Path(__file__).resolve().parents[1] / 'extractor_reconstruction/visual/extract_visual.py'
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if file_sha(source) != matcher['pinned_video_utilities_sha256'] or file_sha(ffmpeg) != config['ffmpeg']['sha256']:
        raise ValueError('Review decoding must retain the authenticated frozen video utilities')
    utils = frozen_video_utilities(source)
    return utils.video_frames(ffmpeg, row['video_path'],
        (row['media_start_seconds'], row['media_end_seconds']),
        {'width': protocol['decode_size'][0], 'height': protocol['decode_size'][1], 'fps': protocol['fps']})


def _write_image(path, array):
    import cv2
    if not cv2.imwrite(str(path), array):
        raise OSError('Could not write a private blind-review image')


def _crop_references(assets, row, case, private_dir):
    key = row_key(row)
    result = []
    legacy = assets.get('crops', {}).get(row['split'], {}).get('v0', {}).get(key)
    if legacy is not None:
        values = read_gray_sample(legacy)
        if len(values):
            result.append(('frozen_v0', values))
    cache = Path(private_dir) / 'cases' / row['split'] / ('_'.join(map(str, key)) + '.npz')
    meta = cache.with_suffix('.json')
    if cache.is_file() and meta.is_file():
        cached = json.loads(meta.read_text())
        # Postprocessing may select a different anonymous track. Never imply
        # stale pre-postprocessing crop pixels represent that updated selection.
        same_selection = cached.get('selected', {}).get('combined') == case.get('selected', {}).get('combined')
        if same_selection:
            if cached['feature_archive_sha256'] != file_sha(cache):
                raise ValueError('Review crop cache differs from its signed worker record')
            with np.load(cache, allow_pickle=False) as package:
                if 'review_combined' in package.files:
                    values = package['review_combined']
                    if values.dtype != np.uint8 or values.ndim != 3 or values.shape[1:] != (64, 64):
                        raise ValueError('Invalid private review-crop layout')
                    if len(values):
                        indices = np.unique(np.linspace(0, len(values) - 1, min(3, len(values)), dtype=int))
                        result.append(('current_cached_selection', values[indices]))
    return result


def _materialize(assets, row, case, protocol, private_dir, case_dir, review_id):
    """Create neutral media evidence for a selected case; all identifying mapping stays outside."""
    result = {'media_status': 'source_unavailable', 'anchors': [], 'roi_alias_mapping': {}, 'crop_panel_mapping': []}
    if not row['video_path']:
        return result
    source = Path(row['video_path']).absolute()
    if file_sha(source) != row['video_sha256']:
        raise ValueError('Selected Train/Validation source media SHA-256 differs')
    (case_dir / 'source.mp4').symlink_to(source)
    result['source_link_created'] = True
    try:
        frames = _decode_frames(assets, row, protocol)
    except (RuntimeError, OSError) as exc:
        result.update(media_status='anchor_decode_unavailable', private_decode_error=str(exc))
        return result
    if not len(frames):
        result['media_status'] = 'empty_video'
        return result
    import cv2
    indices = [int((len(frames) - 1) * q) for q in ANCHORS]
    tracks = case.get('tracks', [])
    track_order = sorted(range(len(tracks)), key=lambda i: _digest([review_id, 'roi', i]))
    aliases = {index: 'ROI ' + (chr(65 + rank) if rank < 26 else str(rank + 1))
               for rank, index in enumerate(track_order)}
    result['roi_alias_mapping'] = {aliases[i]: i for i in track_order}
    contacts = []
    origin = float(row['media_start_seconds'] or 0.)
    for number, index in enumerate(indices, 1):
        frame = frames[index].copy()
        _write_image(case_dir / f'anchor_{number}.png', frame)
        overlay = frame.copy()
        for track_index in track_order:
            boxes = np.asarray(tracks[track_index].get('frame_boxes', []), dtype=float)
            if boxes.size == 0:
                continue
            if boxes.ndim != 2 or boxes.shape[1] != 5 or not np.isfinite(boxes).all() or np.any(np.diff(boxes[:, 0]) <= 0):
                raise ValueError('Private track boxes are malformed')
            if not boxes[0, 0] <= index <= boxes[-1, 0]:
                continue
            x, y, w, h = [float(np.interp(index, boxes[:, 0], boxes[:, j])) for j in range(1, 5)]
            left, top = max(0, int(x)), max(0, int(y))
            right, bottom = min(frame.shape[1] - 1, int(x + w)), min(frame.shape[0] - 1, int(y + h))
            approximate = index not in boxes[:, 0]
            cv2.rectangle(overlay, (left, top), (right, bottom), (0, 180, 255), 1)
            cv2.putText(overlay, aliases[track_index] + ('~' if approximate else ''),
                        (left, max(top - 3, 9)), cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 180, 255), 1)
        contacts.append(overlay)
        result['anchors'].append({'number': number, 'frame': index,
            'relative_seconds': index / protocol['fps'], 'source_seconds': origin + index / protocol['fps']})
    _write_image(case_dir / 'roi_contact.png', np.concatenate(contacts, axis=1))
    refs = _crop_references(assets, row, case, private_dir)
    if refs:
        refs.sort(key=lambda r: _digest([review_id, r[0]]))
        board = np.full((len(refs) * 90, 3 * 64, 3), 245, dtype=np.uint8)
        for index, (private_name, values) in enumerate(refs):
            alias = 'View ' + chr(65 + index)
            result['crop_panel_mapping'].append({'alias': alias, 'private_source': private_name, 'sampled_crops': len(values)})
            cv2.putText(board, alias, (3, index * 90 + 17), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 1)
            for column, value in enumerate(values[:3]):
                board[index * 90 + 22:index * 90 + 86, column * 64:(column + 1) * 64] = cv2.cvtColor(value, cv2.COLOR_GRAY2BGR)
        _write_image(case_dir / 'crop_reference.png', board)
    result['media_status'] = 'prepared'
    return result


def _json(path, value):
    def default(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, default=default) + '\n')


def _csv(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def prepare_review(assets, records, protocol, private_dir):
    """Write only a private blind packet and aggregate n=0 human-quality evidence.

    private_dir is the final run root containing cases/. Existing review answers
    are never read, modified or overwritten. Only reviewer_packet is shareable
    with the two human reviewers; private_mapping.json must remain private.
    """
    selected, counts = sample_cases(assets, records, protocol)
    private_dir = Path(private_dir)
    root = private_dir / 'blind_review'
    if root.exists() and any(root.iterdir()):
        raise ValueError('Existing blind-review materials or answers must not be overwritten')
    packet = root / 'reviewer_packet'
    packet.mkdir(parents=True, mode=0o700)
    root.chmod(0o700)
    salt = secrets.token_hex(32)
    for sample in selected:
        sample['review_id'] = 'R-' + _digest([salt, sample['split'], sample['key']])[:20]
    selected.sort(key=lambda r: r['review_id'])
    mapping, meta, forms, region_forms = {}, [], [], []
    media_counts = {'selected_cases': len(selected), 'source_video_links': 0, 'anchor_contact_cases': 0,
                    'crop_reference_cases': 0, 'media_unavailable_cases': 0}
    for sample in selected:
        review_id, row, case = sample['review_id'], sample['row'], sample['case']
        case_dir = packet / 'cases' / review_id
        case_dir.mkdir(parents=True)
        evidence = _materialize(assets, row, case, protocol, private_dir, case_dir, review_id)
        media_counts['source_video_links'] += int(evidence.get('source_link_created', False))
        media_counts['anchor_contact_cases'] += int(evidence['media_status'] == 'prepared')
        media_counts['crop_reference_cases'] += int(bool(evidence.get('crop_panel_mapping')))
        media_counts['media_unavailable_cases'] += int(evidence['media_status'] != 'prepared')
        mapping[review_id] = {'split': sample['split'], 'stratum': sample['stratum'],
            'source_key': sample['key'], 'source_row': row, 'sample_hash': sample['sample_hash'],
            'selected_track_indices': case.get('selected', {}), 'tracks': case.get('tracks', []),
            'standard_tracks': case.get('standard_tracks', []),
            'improved_tracks': case.get('improved_tracks', []),
            'selected_track_namespaces': {'talknet': 'standard_tracks', 'light_asd': 'standard_tracks',
                                           'combined': 'tracks'},
            'combined_route': case.get('methods', {}).get('combined', {}).get('route'), 'evidence': evidence}
        start, end = row['media_start_seconds'], row['media_end_seconds']
        item = {'review_id': review_id, 'target_role': row['speaker'],
                'clip_start_seconds': 0 if start is None else start, 'clip_end_seconds': '' if end is None else end,
                'case_page': f'cases/{review_id}/index.html'}
        for i in range(1, 4):
            anchors = evidence['anchors']
            item[f'anchor_{i}_source_seconds'] = anchors[i - 1]['source_seconds'] if len(anchors) >= i else ''
        meta.append(item)
        forms.append({**item, **dict.fromkeys(ANSWER_FIELDS, '')})
        references = []
        origin = float(start or 0.)
        for alias, index in evidence.get('roi_alias_mapping', {}).items():
            track = case['tracks'][index]
            boxes = track.get('frame_boxes', [])
            first = track.get('start', boxes[0][0] if boxes else 0)
            stop = track.get('stop', boxes[-1][0] + 1 if boxes else 0)
            references.append({'review_id': review_id, 'reference_alias': alias,
                'start_source_seconds': origin + first / protocol['fps'],
                'end_source_seconds': origin + stop / protocol['fps'], 'case_page': item['case_page']})
        for view in evidence.get('crop_panel_mapping', []):
            references.append({'review_id': review_id, 'reference_alias': view['alias'],
                'start_source_seconds': item['clip_start_seconds'], 'end_source_seconds': item['clip_end_seconds'],
                'case_page': item['case_page']})
        region_forms.extend({**reference, **dict.fromkeys(REGION_ANSWER_FIELDS, '')} for reference in references)
        region_fields = ('review_id', 'reference_alias', 'start_source_seconds', 'end_source_seconds', 'case_page')
        _csv(case_dir / 'references.csv', references, region_fields)
        fragment = f'#t={float(start or 0.):.6f}' + (f',{float(end):.6f}' if end is not None else '')
        page = ['<!doctype html><meta charset="utf-8">', f'<title>{review_id}</title>',
                f'<h1>{review_id}</h1><p>Target role: {escape(str(row["speaker"]))}</p>',
                '<p>Listen at normal speed before consulting the reference images. Enter your independent answers in your own CSV.</p>']
        if evidence.get('source_link_created'):
            page.append(f'<video controls preload="metadata" src="source.mp4{fragment}"></video>')
            page.append(f'<p>Review from {float(start or 0.):.6f} seconds to {escape(str(end)) if end is not None else "the end of the file"}.</p>')
        else:
            page.append('<p>No playable file is available in this packet. Leave localization empty when it cannot be judged.</p>')
        for anchor in evidence['anchors']:
            i = anchor['number']
            page.append(f'<h2>Anchor {i}: {anchor["source_seconds"]:.3f} seconds</h2><img src="anchor_{i}.png" style="max-width:100%">')
        if evidence['anchors']:
            page.append('<h2>ROI references</h2><img src="roi_contact.png" style="max-width:100%">')
        if references:
            page.append('<p>Use references.csv for each neutral reference and its source-video bounds. Judge each reference independently in your own regions form.</p>')
        if evidence.get('crop_panel_mapping'):
            page.append('<h2>Crop references</h2><img src="crop_reference.png">')
        (case_dir / 'index.html').write_text('\n'.join(page) + '\n', encoding='utf-8')
    meta_fields = ('review_id', 'target_role', 'clip_start_seconds', 'clip_end_seconds', 'case_page',
                   'anchor_1_source_seconds', 'anchor_2_source_seconds', 'anchor_3_source_seconds')
    _csv(packet / 'cases.csv', meta, meta_fields)
    for name in ('reviewer1.csv', 'reviewer2.csv'):
        _csv(packet / name, forms, (*meta_fields, *ANSWER_FIELDS))
    region_fields = ('review_id', 'reference_alias', 'start_source_seconds', 'end_source_seconds', 'case_page')
    for name in ('reviewer1_regions.csv', 'reviewer2_regions.csv'):
        _csv(packet / name, region_forms, (*region_fields, *REGION_ANSWER_FIELDS))
    labels = ', '.join(protocol['blind_review']['labels'])
    instructions = f'''# Independent human localization and speaking review

Two human reviewers must work independently. Give each reviewer their own blank CSV; do not reveal the other reviewer's answers. No answer has been supplied or inferred here.

Open cases.csv and each opaque case page. Listen to the source video at real-time speed within the stated bounds. Identify the named target role, including across shots, and inspect the complete segment before consulting ROI or crop references. Reference regions are proposals, not human truth. Do not assume a drawn region belongs to the target.

At all three anchors enter visibility, whether the target is audibly speaking, and the target's normalized box x1,y1,x2,y2 in [0,1] relative to the entire unmarked displayed frame, including letterbox borders. Leave coordinates empty for invisible, uncertain or unavailable targets; do not fill them with zero. A ~ suffix on an ROI name denotes an interpolated region. Crop references are not guaranteed to correspond one-to-one to the three temporal anchors.

Review full tracks and shot changes. The overall_label options are: {labels}. Enter yes/no/uncertain for visibility, speaking and track switching; add uncertainty notes when necessary. Uncertain, unscorable or conflicting judgments do not pass. A favorable outcome requires two independent matching identity and speaking judgments; these blank forms provide no such outcome.

After independent target localization, complete your own regions CSV for every neutral ROI or View alias. Compare each proposed identity and its speaking behavior to the named role using the source video and the stated bounds. A static crop alone cannot establish speaking: use uncertain or unscorable if its source-time correspondence cannot be established. Reference aliases do not indicate a preferred or accepted choice. The private adjudication mapping, unavailable to reviewers, will later relate independent localization and reference judgments to the actual retained input.

Only the case ID, role and media evidence are supplied. Do not infer results from file availability. Keep each reviewer's answers separate until independent submission. This is a grouped stratified sample: later population estimates require the sampling design and Dialogue clustering, rather than treating a balanced sample's unweighted fraction as overall accuracy.
'''
    (packet / 'INSTRUCTIONS.md').write_text(instructions, encoding='utf-8')
    _json(root / 'private_mapping.json', {'private_blinding_salt': salt,
        'protocol_blind_review': protocol['blind_review'],
        'packet_scope': 'Combined/legacy confirmation materials; ROI aliases refer to active case.tracks. The packet does not cover every standalone-method track or constitute an independently sampled standalone ASD accuracy audit.',
        'cases': mapping})
    (root / 'private_mapping.json').chmod(0o600)
    quality = {'annotations_received': 0, 'reviewers_completed': 0, 'manual_status': 'not_estimable',
        'manual_estimate': {'status': 'not_estimable', 'n': 0, 'estimate': None, 'confidence_interval': None,
                            'reason': 'Only blank independent human annotation forms have been prepared'},
        'human_review_status': REVIEW, 'blind_sample_counts': counts, 'blind_material_counts': media_counts,
        'neutral_reference_rows_per_reviewer': len(region_forms),
        'sampling': 'Confirmation only; rare strata first; frozen hash within stratum; no Dialogue reused anywhere within a split; shortfalls retained',
        'population_estimate_warning': 'Balanced strata and grouped sampling require sampling weights/design and Dialogue clustering; no human population estimate is available',
        'private_artifacts_excluded_from_publication': True, 'automatic_agreement_is_matching_accuracy': False,
        'packet_accuracy_scope': 'No accuracy estimate. Combined/legacy confirmation materials do not constitute a complete standalone ASD method audit.',
        'reviewer_answers_all_blank': True,
        'private_mapping_sha256': file_sha(root / 'private_mapping.json')}
    _json(root / 'quality.json', quality)
    return quality
