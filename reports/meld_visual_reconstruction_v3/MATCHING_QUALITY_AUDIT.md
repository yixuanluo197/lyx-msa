# 人脸—说话人匹配质量审计

`PENDING_HUMAN_REVIEW`

收到的人工标注：0；完成审阅者：0。人工匹配估计状态：`not_estimable`。

当前没有足够人工审核时，匹配正确率和可靠覆盖均不可估计，不计算置信区间。技术接受率、检测器分数、ASD score、跨方法 agreement 与匹配正确率是不同量，不能互换。

## 盲审样本与人工证据

```json
{
  "blind_sample_counts": {
    "train": {
      "newly_accepted": {
        "available_cases": 2520,
        "available_dialogues": 695,
        "selected_cases": 30,
        "selected_dialogues": 30,
        "shortfall": 0,
        "shortfall_policy": "Do not reuse a Dialogue across strata or substitute development cases",
        "target_cases": 30
      },
      "originally_accepted": {
        "available_cases": 3259,
        "available_dialogues": 718,
        "selected_cases": 30,
        "selected_dialogues": 30,
        "shortfall": 0,
        "shortfall_policy": "Do not reuse a Dialogue across strata or substitute development cases",
        "target_cases": 30
      },
      "still_rejected": {
        "available_cases": 2377,
        "available_dialogues": 732,
        "selected_cases": 30,
        "selected_dialogues": 30,
        "shortfall": 0,
        "shortfall_policy": "Do not reuse a Dialogue across strata or substitute development cases",
        "target_cases": 30
      }
    },
    "validation": {
      "newly_accepted": {
        "available_cases": 252,
        "available_dialogues": 76,
        "selected_cases": 30,
        "selected_dialogues": 30,
        "shortfall": 0,
        "shortfall_policy": "Do not reuse a Dialogue across strata or substitute development cases",
        "target_cases": 30
      },
      "originally_accepted": {
        "available_cases": 349,
        "available_dialogues": 81,
        "selected_cases": 23,
        "selected_dialogues": 23,
        "shortfall": 7,
        "shortfall_policy": "Do not reuse a Dialogue across strata or substitute development cases",
        "target_cases": 30
      },
      "still_rejected": {
        "available_cases": 240,
        "available_dialogues": 77,
        "selected_cases": 30,
        "selected_dialogues": 30,
        "shortfall": 0,
        "shortfall_policy": "Do not reuse a Dialogue across strata or substitute development cases",
        "target_cases": 30
      }
    }
  },
  "annotations_received": 0,
  "reviewers_completed": 0,
  "manual_estimate": {
    "status": "not_estimable",
    "estimate": null,
    "confidence_interval": null,
    "reason": "No human matching annotations received"
  }
}
```

## 技术诊断

```json
{
  "automatic_agreement_is_matching_accuracy": false,
  "by_split": [
    {
      "any_face_detection_observed": 9957,
      "any_usable_track_observed": 9856,
      "asd_acceptance_agreement": 0.882670938031835,
      "asd_acceptance_agreement_count": 8817,
      "asd_acceptance_agreement_denominator": 9989,
      "asd_both_accepted": 5437,
      "asd_selected_track_agreement": 0.9836306786830973,
      "asd_selected_track_agreement_count": 5348,
      "asd_selected_track_agreement_denominator": 5437,
      "asd_track_score_layers": [
        {
          "active_fraction": {
            "maximum": 1.0,
            "median": 0.0,
            "minimum": 0.0,
            "n": 31884,
            "p10": 0.0,
            "p90": 0.8478260869565217
          },
          "frontend": "standard",
          "identity_conflict_scored_tracks": 3627,
          "interpretation": "Descriptive frozen model outputs; no threshold selection and no matching accuracy estimate",
          "mean_speaking_logit": {
            "maximum": 3.8630475386463363,
            "median": -1.9292949158230992,
            "minimum": -4.874955463409424,
            "n": 31884,
            "p10": -3.7487966357457516,
            "p90": 1.6791036180750685
          },
          "model": "talknet",
          "split": "train"
        },
        {
          "active_fraction": {
            "maximum": 1.0,
            "median": 0.0,
            "minimum": 0.0,
            "n": 31884,
            "p10": 0.0,
            "p90": 0.8484848484848485
          },
          "frontend": "standard",
          "identity_conflict_scored_tracks": 3627,
          "interpretation": "Descriptive frozen model outputs; no threshold selection and no matching accuracy estimate",
          "mean_speaking_logit": {
            "maximum": 2.1946782614420917,
            "median": -1.1154709591947753,
            "minimum": -4.126176412554755,
            "n": 31884,
            "p10": -2.45287571772933,
            "p90": 1.0173531425474034
          },
          "model": "light_asd",
          "split": "train"
        },
        {
          "active_fraction": {
            "maximum": 1.0,
            "median": 0.0,
            "minimum": 0.0,
            "n": 17614,
            "p10": 0.0,
            "p90": 0.5
          },
          "frontend": "improved",
          "identity_conflict_scored_tracks": 1298,
          "interpretation": "Descriptive frozen model outputs; no threshold selection and no matching accuracy estimate",
          "mean_speaking_logit": {
            "maximum": 3.6731587004277015,
            "median": -2.4624248981475834,
            "minimum": -4.900235309320338,
            "n": 17614,
            "p10": -3.770687053884779,
            "p90": -0.15416372942683698
          },
          "model": "talknet",
          "split": "train"
        },
        {
          "active_fraction": {
            "maximum": 1.0,
            "median": 0.0,
            "minimum": 0.0,
            "n": 17614,
            "p10": 0.0,
            "p90": 0.5428571428571428
          },
          "frontend": "improved",
          "identity_conflict_scored_tracks": 1298,
          "interpretation": "Descriptive frozen model outputs; no threshold selection and no matching accuracy estimate",
          "mean_speaking_logit": {
            "maximum": 1.956595261630259,
            "median": -1.3571617741157664,
            "minimum": -3.9797132453139947,
            "n": 17614,
            "p10": -2.418386509021123,
            "p90": -0.07083074853727286
          },
          "model": "light_asd",
          "split": "train"
        }
      ],
      "candidate_envelope_interpretation": "Observed detection/tracking envelope for this frontend; not a rigorous ceiling on actual recoverability: detections can miss faces and usable tracks need not belong to the target",
      "combined": {
        "candidate_acceptance_without_current_media": 0,
        "reason_counts": {
          "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 288,
          "ANONYMOUS_DIALOGUE_ASD_LINK": 279,
          "ASD_CONSENSUS": 2806,
          "ASD_MODELS_DISAGREE": 7,
          "CROSS_SHOT_IDENTITY_AMBIGUOUS": 30,
          "INCOMPLETE_MODEL_CONSENSUS": 203,
          "INSUFFICIENT_ACTIVE_FRACTION": 196,
          "MISSING_VIDEO": 1,
          "MULTIPLE_SPEAKERS_AMBIGUOUS": 152,
          "NO_CONFIDENT_ACTIVE_SPEAKER": 1883,
          "NO_STABLE_TRACK": 132,
          "RETAIN_ORIGINAL_FROZEN_FEATURE": 4012
        },
        "retained_original": 4012,
        "retention_rate": 1.0,
        "route_counts": {
          "anonymous_dialogue": 279,
          "improved": 3235,
          "legacy_retained": 4012,
          "standard": 2462,
          "unspecified": 1
        }
      },
      "decode_reason_counts": {
        "MISSING_VIDEO": 1
      },
      "frontend_layers": [
        {
          "alignment_failed": 38820,
          "alignment_failed_definition": "Recorded events mix rejected per-face alignment and rejected per-track crop/identity alignment; not a single common-denominator rate",
          "alignment_fallback": 0,
          "attempted_clips": 9988,
          "clips_with_missing_target_template_track_observed": 1655,
          "clips_with_multiple_raw_tracks_in_same_shot_proxy": 7614,
          "clips_with_multiple_usable_tracks_in_same_shot_proxy": 6562,
          "decoded_frames_25fps": 782606,
          "detected_frames": 167899,
          "detected_frames_definition": "Frontend field counts frames with retained aligned observations; detections counts all raw detector candidates",
          "detection_frames": 173109,
          "detections": 359128,
          "frontend": "standard",
          "interpretation": "Recorded technical counts only. Small/alignment/short/multiple-track events are algorithmic proxies, not target visibility or identity truth. Multiple tracks can be fragments of one face.",
          "raw_tracks": 53122,
          "short_raw_track_fraction": 0.39979669440156623,
          "short_tracks": 21238,
          "shots": 12943,
          "side_face_observation_status": "not_estimable_no_pose_measurement_recorded",
          "small_face": 15858,
          "small_face_detection_fraction": 0.04415695796484819,
          "split": "train",
          "total_canonical_clips": 9989,
          "track_diagnostic_reason_counts": {
            "ASD_CANDIDATE_TRACK": 28257,
            "IDENTITY_CONFLICT": 3627,
            "SHORT_OR_FRAGMENTED_TRACK": 21238
          },
          "usable_tracks": 31884,
          "usable_tracks_with_target_template_observed": 26271,
          "usable_tracks_without_target_template_observed": 5613
        },
        {
          "alignment_failed": 0,
          "alignment_failed_definition": "Recorded events mix rejected per-face alignment and rejected per-track crop/identity alignment; not a single common-denominator rate",
          "alignment_fallback": 25652,
          "attempted_clips": 3514,
          "clips_with_missing_target_template_track_observed": 830,
          "clips_with_multiple_raw_tracks_in_same_shot_proxy": 3089,
          "clips_with_multiple_usable_tracks_in_same_shot_proxy": 2874,
          "decoded_frames_25fps": 222273,
          "detected_frames": 76153,
          "detected_frames_definition": "Frontend field counts frames with retained aligned observations; detections counts all raw detector candidates",
          "detection_frames": 78594,
          "detections": 193568,
          "frontend": "improved",
          "interpretation": "Recorded technical counts only. Small/alignment/short/multiple-track events are algorithmic proxies, not target visibility or identity truth. Multiple tracks can be fragments of one face.",
          "raw_tracks": 28112,
          "short_raw_track_fraction": 0.37343483210017075,
          "short_tracks": 10498,
          "shots": 4229,
          "side_face_observation_status": "not_estimable_no_pose_measurement_recorded",
          "small_face": 1092,
          "small_face_detection_fraction": 0.005641428335262027,
          "split": "train",
          "total_canonical_clips": 9989,
          "track_diagnostic_reason_counts": {
            "ASD_CANDIDATE_TRACK": 16316,
            "IDENTITY_CONFLICT": 1298,
            "SHORT_OR_FRAGMENTED_TRACK": 10498
          },
          "usable_tracks": 17614,
          "usable_tracks_with_target_template_observed": 13160,
          "usable_tracks_without_target_template_observed": 4454
        }
      ],
      "frontend_observed_cases": 9988,
      "improved_usable_track_observed": 3382,
      "interpretation": "Automatic agreement and retained legacy acceptance are proxies only; no human target/speaking truth",
      "light_asd": {
        "candidate_acceptance_without_current_media": 0,
        "reason_counts": {
          "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 409,
          "ASD_ACTIVE_TRACK": 5949,
          "CROSS_SHOT_IDENTITY_AMBIGUOUS": 142,
          "INSUFFICIENT_ACTIVE_FRACTION": 62,
          "MISSING_VIDEO": 1,
          "MULTIPLE_SPEAKERS_AMBIGUOUS": 293,
          "NO_CONFIDENT_ACTIVE_SPEAKER": 2894,
          "NO_STABLE_TRACK": 239
        },
        "retained_original": 2941,
        "retention_rate": 0.7330508474576272,
        "route_counts": {
          "unspecified": 9989
        }
      },
      "matching_accuracy_estimated": false,
      "missing_original_media_current_asset_count": 1,
      "n_cases": 9989,
      "original_failure_with_any_usable_track": 5844,
      "selection_decision_layers": [
        {
          "clips_with_recorded_shot_decisions": 9749,
          "interpretation": "Recorded decisions from the final attempted route. For combined, earlier failed standard-route decisions can be absent when improved-route decisions replace them; an empty-shot or cross-shot final rejection can lack a dedicated decision row.",
          "method": "talknet",
          "selected_known_target_identity_score": {
            "maximum": 0.92112797498703,
            "median": 0.6140530705451965,
            "minimum": -0.05552569031715393,
            "n": 5233,
            "p10": 0.46666043996810913,
            "p90": 0.7262203693389893
          },
          "selected_track_evidence_counts": {
            "accepted_cases_without_selected_track_evidence": 0,
            "selected_tracks": 6297,
            "selected_tracks_with_identity_conflict": 0,
            "selected_tracks_with_target_template": 5233,
            "selected_tracks_without_target_template": 1064
          },
          "shot_decision_reason_counts": {
            "talknet": {
              "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 1118,
              "ASD_ACTIVE_TRACK": 6599,
              "INSUFFICIENT_ACTIVE_FRACTION": 132,
              "MULTIPLE_SPEAKERS_AMBIGUOUS": 178,
              "NO_CONFIDENT_ACTIVE_SPEAKER": 4227
            }
          },
          "shot_top_track_margin_distributions": {
            "talknet": {
              "maximum": 7.833533336267326,
              "median": 2.0608496658059297,
              "minimum": 0.00033197960712838537,
              "n": 7436,
              "p10": 0.27306202949795527,
              "p90": 4.757007631034863
            }
          },
          "split": "train"
        },
        {
          "clips_with_recorded_shot_decisions": 9749,
          "interpretation": "Recorded decisions from the final attempted route. For combined, earlier failed standard-route decisions can be absent when improved-route decisions replace them; an empty-shot or cross-shot final rejection can lack a dedicated decision row.",
          "method": "light_asd",
          "selected_known_target_identity_score": {
            "maximum": 0.92112797498703,
            "median": 0.6149812936782837,
            "minimum": 0.01698353886604309,
            "n": 5120,
            "p10": 0.46730857193470005,
            "p90": 0.7263795018196106
          },
          "selected_track_evidence_counts": {
            "accepted_cases_without_selected_track_evidence": 0,
            "selected_tracks": 6142,
            "selected_tracks_with_identity_conflict": 0,
            "selected_tracks_with_target_template": 5120,
            "selected_tracks_without_target_template": 1022
          },
          "shot_decision_reason_counts": {
            "light_asd": {
              "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 1083,
              "ASD_ACTIVE_TRACK": 6439,
              "INSUFFICIENT_ACTIVE_FRACTION": 83,
              "MULTIPLE_SPEAKERS_AMBIGUOUS": 339,
              "NO_CONFIDENT_ACTIVE_SPEAKER": 4310
            }
          },
          "shot_top_track_margin_distributions": {
            "light_asd": {
              "maximum": 5.053920709779338,
              "median": 1.2520217887403078,
              "minimum": 3.4928321838378906e-05,
              "n": 7436,
              "p10": 0.18724832632800648,
              "p90": 2.9872506889788544
            }
          },
          "split": "train"
        },
        {
          "clips_with_recorded_shot_decisions": 9856,
          "interpretation": "Recorded decisions from the final attempted route. For combined, earlier failed standard-route decisions can be absent when improved-route decisions replace them; an empty-shot or cross-shot final rejection can lack a dedicated decision row.",
          "method": "combined",
          "selected_known_target_identity_score": {
            "maximum": 0.9185676574707031,
            "median": 0.5854752361774445,
            "minimum": 0.04228232055902481,
            "n": 2112,
            "p10": 0.40222221910953526,
            "p90": 0.7211767315864563
          },
          "selected_track_evidence_counts": {
            "accepted_cases_without_selected_track_evidence": 0,
            "legacy_retained_cases_excluded_from_new_track_evidence": 4012,
            "selected_tracks": 3131,
            "selected_tracks_with_identity_conflict": 0,
            "selected_tracks_with_target_template": 2112,
            "selected_tracks_without_target_template": 1019
          },
          "shot_decision_reason_counts": {
            "joint_selection": {
              "ASD_MODELS_DISAGREE": 17
            },
            "light_asd": {
              "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 1036,
              "ASD_ACTIVE_TRACK": 6181,
              "INSUFFICIENT_ACTIVE_FRACTION": 600,
              "MULTIPLE_SPEAKERS_AMBIGUOUS": 304,
              "NO_CONFIDENT_ACTIVE_SPEAKER": 4277
            },
            "talknet": {
              "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 1054,
              "ASD_ACTIVE_TRACK": 6295,
              "INSUFFICIENT_ACTIVE_FRACTION": 706,
              "MULTIPLE_SPEAKERS_AMBIGUOUS": 149,
              "NO_CONFIDENT_ACTIVE_SPEAKER": 4194
            }
          },
          "shot_top_track_margin_distributions": {
            "light_asd": {
              "maximum": 5.053920709779338,
              "median": 1.1730646258341026,
              "minimum": 0.00019622428549664894,
              "n": 8089,
              "p10": 0.1641690186879379,
              "p90": 2.9237228974446294
            },
            "talknet": {
              "maximum": 7.833533336267326,
              "median": 1.9498804919305257,
              "minimum": 0.00019502639770507812,
              "n": 8089,
              "p10": 0.26166144069885056,
              "p90": 4.703401885980886
            }
          },
          "split": "train"
        }
      ],
      "split": "train",
      "standard_usable_track_observed": 9749,
      "talknet": {
        "candidate_acceptance_without_current_media": 0,
        "reason_counts": {
          "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 451,
          "ASD_ACTIVE_TRACK": 6097,
          "CROSS_SHOT_IDENTITY_AMBIGUOUS": 145,
          "INSUFFICIENT_ACTIVE_FRACTION": 104,
          "MISSING_VIDEO": 1,
          "MULTIPLE_SPEAKERS_AMBIGUOUS": 145,
          "NO_CONFIDENT_ACTIVE_SPEAKER": 2807,
          "NO_STABLE_TRACK": 239
        },
        "retained_original": 3025,
        "retention_rate": 0.753988035892323,
        "route_counts": {
          "unspecified": 9989
        }
      }
    },
    {
      "any_face_detection_observed": 1105,
      "any_usable_track_observed": 1090,
      "asd_acceptance_agreement": 0.8710550045085663,
      "asd_acceptance_agreement_count": 966,
      "asd_acceptance_agreement_denominator": 1109,
      "asd_both_accepted": 607,
      "asd_selected_track_agreement": 0.9818780889621087,
      "asd_selected_track_agreement_count": 596,
      "asd_selected_track_agreement_denominator": 607,
      "asd_track_score_layers": [
        {
          "active_fraction": {
            "maximum": 1.0,
            "median": 0.0,
            "minimum": 0.0,
            "n": 3284,
            "p10": 0.0,
            "p90": 0.869221967963387
          },
          "frontend": "standard",
          "identity_conflict_scored_tracks": 507,
          "interpretation": "Descriptive frozen model outputs; no threshold selection and no matching accuracy estimate",
          "mean_speaking_logit": {
            "maximum": 3.74565109297088,
            "median": -1.808731512636201,
            "minimum": -4.7990146093471076,
            "n": 3284,
            "p10": -3.7609629527727764,
            "p90": 1.8453137294105884
          },
          "model": "talknet",
          "split": "validation"
        },
        {
          "active_fraction": {
            "maximum": 1.0,
            "median": 0.0,
            "minimum": 0.0,
            "n": 3284,
            "p10": 0.0,
            "p90": 0.8823529411764706
          },
          "frontend": "standard",
          "identity_conflict_scored_tracks": 507,
          "interpretation": "Descriptive frozen model outputs; no threshold selection and no matching accuracy estimate",
          "mean_speaking_logit": {
            "maximum": 2.1181279525160788,
            "median": -1.0725502328326306,
            "minimum": -4.003563208239419,
            "n": 3284,
            "p10": -2.446976324147785,
            "p90": 1.1135474995180306
          },
          "model": "light_asd",
          "split": "validation"
        },
        {
          "active_fraction": {
            "maximum": 1.0,
            "median": 0.0,
            "minimum": 0.0,
            "n": 1566,
            "p10": 0.0,
            "p90": 0.5173237753882916
          },
          "frontend": "improved",
          "identity_conflict_scored_tracks": 169,
          "interpretation": "Descriptive frozen model outputs; no threshold selection and no matching accuracy estimate",
          "mean_speaking_logit": {
            "maximum": 3.0722975189250614,
            "median": -2.3593709249869583,
            "minimum": -4.837885318263885,
            "n": 1566,
            "p10": -3.677628457546234,
            "p90": -0.07636156518717069
          },
          "model": "talknet",
          "split": "validation"
        },
        {
          "active_fraction": {
            "maximum": 1.0,
            "median": 0.0,
            "minimum": 0.0,
            "n": 1566,
            "p10": 0.0,
            "p90": 0.5875959079283888
          },
          "frontend": "improved",
          "identity_conflict_scored_tracks": 169,
          "interpretation": "Descriptive frozen model outputs; no threshold selection and no matching accuracy estimate",
          "mean_speaking_logit": {
            "maximum": 1.6685643002230635,
            "median": -1.2705960717911904,
            "minimum": -3.683432321548462,
            "n": 1566,
            "p10": -2.362561078934834,
            "p90": 0.020108227218900408
          },
          "model": "light_asd",
          "split": "validation"
        }
      ],
      "candidate_envelope_interpretation": "Observed detection/tracking envelope for this frontend; not a rigorous ceiling on actual recoverability: detections can miss faces and usable tracks need not belong to the target",
      "combined": {
        "candidate_acceptance_without_current_media": 0,
        "reason_counts": {
          "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 28,
          "ANONYMOUS_DIALOGUE_ASD_LINK": 33,
          "ASD_CONSENSUS": 310,
          "CROSS_SHOT_IDENTITY_AMBIGUOUS": 2,
          "INCOMPLETE_MODEL_CONSENSUS": 27,
          "INSUFFICIENT_ACTIVE_FRACTION": 19,
          "MISSING_VIDEO": 1,
          "MULTIPLE_SPEAKERS_AMBIGUOUS": 17,
          "NO_CONFIDENT_ACTIVE_SPEAKER": 209,
          "NO_STABLE_TRACK": 18,
          "RETAIN_ORIGINAL_FROZEN_FEATURE": 445
        },
        "retained_original": 445,
        "retention_rate": 1.0,
        "route_counts": {
          "anonymous_dialogue": 33,
          "improved": 346,
          "legacy_retained": 445,
          "standard": 284,
          "unspecified": 1
        }
      },
      "decode_reason_counts": {
        "MISSING_VIDEO": 1
      },
      "frontend_layers": [
        {
          "alignment_failed": 3364,
          "alignment_failed_definition": "Recorded events mix rejected per-face alignment and rejected per-track crop/identity alignment; not a single common-denominator rate",
          "alignment_fallback": 0,
          "attempted_clips": 1108,
          "clips_with_missing_target_template_track_observed": 152,
          "clips_with_multiple_raw_tracks_in_same_shot_proxy": 824,
          "clips_with_multiple_usable_tracks_in_same_shot_proxy": 712,
          "decoded_frames_25fps": 86277,
          "detected_frames": 18471,
          "detected_frames_definition": "Frontend field counts frames with retained aligned observations; detections counts all raw detector candidates",
          "detection_frames": 19080,
          "detections": 37454,
          "frontend": "standard",
          "interpretation": "Recorded technical counts only. Small/alignment/short/multiple-track events are algorithmic proxies, not target visibility or identity truth. Multiple tracks can be fragments of one face.",
          "raw_tracks": 5190,
          "short_raw_track_fraction": 0.3672447013487476,
          "short_tracks": 1906,
          "shots": 1423,
          "side_face_observation_status": "not_estimable_no_pose_measurement_recorded",
          "small_face": 1760,
          "small_face_detection_fraction": 0.046990975596731994,
          "split": "validation",
          "total_canonical_clips": 1109,
          "track_diagnostic_reason_counts": {
            "ASD_CANDIDATE_TRACK": 2777,
            "IDENTITY_CONFLICT": 507,
            "SHORT_OR_FRAGMENTED_TRACK": 1906
          },
          "usable_tracks": 3284,
          "usable_tracks_with_target_template_observed": 2835,
          "usable_tracks_without_target_template_observed": 449
        },
        {
          "alignment_failed": 0,
          "alignment_failed_definition": "Recorded events mix rejected per-face alignment and rejected per-track crop/identity alignment; not a single common-denominator rate",
          "alignment_fallback": 2121,
          "attempted_clips": 379,
          "clips_with_missing_target_template_track_observed": 69,
          "clips_with_multiple_raw_tracks_in_same_shot_proxy": 329,
          "clips_with_multiple_usable_tracks_in_same_shot_proxy": 300,
          "decoded_frames_25fps": 22165,
          "detected_frames": 7628,
          "detected_frames_definition": "Frontend field counts frames with retained aligned observations; detections counts all raw detector candidates",
          "detection_frames": 7874,
          "detections": 18111,
          "frontend": "improved",
          "interpretation": "Recorded technical counts only. Small/alignment/short/multiple-track events are algorithmic proxies, not target visibility or identity truth. Multiple tracks can be fragments of one face.",
          "raw_tracks": 2550,
          "short_raw_track_fraction": 0.38588235294117645,
          "short_tracks": 984,
          "shots": 455,
          "side_face_observation_status": "not_estimable_no_pose_measurement_recorded",
          "small_face": 133,
          "small_face_detection_fraction": 0.007343603334989785,
          "split": "validation",
          "total_canonical_clips": 1109,
          "track_diagnostic_reason_counts": {
            "ASD_CANDIDATE_TRACK": 1397,
            "IDENTITY_CONFLICT": 169,
            "SHORT_OR_FRAGMENTED_TRACK": 984
          },
          "usable_tracks": 1566,
          "usable_tracks_with_target_template_observed": 1265,
          "usable_tracks_without_target_template_observed": 301
        }
      ],
      "frontend_observed_cases": 1108,
      "improved_usable_track_observed": 361,
      "interpretation": "Automatic agreement and retained legacy acceptance are proxies only; no human target/speaking truth",
      "light_asd": {
        "candidate_acceptance_without_current_media": 0,
        "reason_counts": {
          "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 48,
          "ASD_ACTIVE_TRACK": 675,
          "CROSS_SHOT_IDENTITY_AMBIGUOUS": 19,
          "INSUFFICIENT_ACTIVE_FRACTION": 7,
          "MISSING_VIDEO": 1,
          "MULTIPLE_SPEAKERS_AMBIGUOUS": 31,
          "NO_CONFIDENT_ACTIVE_SPEAKER": 294,
          "NO_STABLE_TRACK": 34
        },
        "retained_original": 337,
        "retention_rate": 0.7573033707865169,
        "route_counts": {
          "unspecified": 1109
        }
      },
      "matching_accuracy_estimated": false,
      "missing_original_media_current_asset_count": 1,
      "n_cases": 1109,
      "original_failure_with_any_usable_track": 645,
      "selection_decision_layers": [
        {
          "clips_with_recorded_shot_decisions": 1074,
          "interpretation": "Recorded decisions from the final attempted route. For combined, earlier failed standard-route decisions can be absent when improved-route decisions replace them; an empty-shot or cross-shot final rejection can lack a dedicated decision row.",
          "method": "talknet",
          "selected_known_target_identity_score": {
            "maximum": 0.7818626761436462,
            "median": 0.6147362589836121,
            "minimum": 0.12644849717617035,
            "n": 599,
            "p10": 0.4822110772132874,
            "p90": 0.7245802879333496
          },
          "selected_track_evidence_counts": {
            "accepted_cases_without_selected_track_evidence": 0,
            "selected_tracks": 702,
            "selected_tracks_with_identity_conflict": 0,
            "selected_tracks_with_target_template": 599,
            "selected_tracks_without_target_template": 103
          },
          "shot_decision_reason_counts": {
            "talknet": {
              "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 137,
              "ASD_ACTIVE_TRACK": 731,
              "INSUFFICIENT_ACTIVE_FRACTION": 9,
              "MULTIPLE_SPEAKERS_AMBIGUOUS": 29,
              "NO_CONFIDENT_ACTIVE_SPEAKER": 440
            }
          },
          "shot_top_track_margin_distributions": {
            "talknet": {
              "maximum": 7.445816836573081,
              "median": 1.9420542078893934,
              "minimum": 0.003443862710680312,
              "n": 802,
              "p10": 0.26351656238077154,
              "p90": 4.844770984759229
            }
          },
          "split": "validation"
        },
        {
          "clips_with_recorded_shot_decisions": 1074,
          "interpretation": "Recorded decisions from the final attempted route. For combined, earlier failed standard-route decisions can be absent when improved-route decisions replace them; an empty-shot or cross-shot final rejection can lack a dedicated decision row.",
          "method": "light_asd",
          "selected_known_target_identity_score": {
            "maximum": 0.7818626761436462,
            "median": 0.6157477796077728,
            "minimum": 0.1435469686985016,
            "n": 594,
            "p10": 0.4883665591478348,
            "p90": 0.7251340270042419
          },
          "selected_track_evidence_counts": {
            "accepted_cases_without_selected_track_evidence": 0,
            "selected_tracks": 695,
            "selected_tracks_with_identity_conflict": 0,
            "selected_tracks_with_target_template": 594,
            "selected_tracks_without_target_template": 101
          },
          "shot_decision_reason_counts": {
            "light_asd": {
              "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 140,
              "ASD_ACTIVE_TRACK": 733,
              "INSUFFICIENT_ACTIVE_FRACTION": 11,
              "MULTIPLE_SPEAKERS_AMBIGUOUS": 45,
              "NO_CONFIDENT_ACTIVE_SPEAKER": 417
            }
          },
          "shot_top_track_margin_distributions": {
            "light_asd": {
              "maximum": 4.780644648260884,
              "median": 1.2137174703202267,
              "minimum": 0.0024479925632476807,
              "n": 802,
              "p10": 0.18161085179586664,
              "p90": 3.041590901590371
            }
          },
          "split": "validation"
        },
        {
          "clips_with_recorded_shot_decisions": 1090,
          "interpretation": "Recorded decisions from the final attempted route. For combined, earlier failed standard-route decisions can be absent when improved-route decisions replace them; an empty-shot or cross-shot final rejection can lack a dedicated decision row.",
          "method": "combined",
          "selected_known_target_identity_score": {
            "maximum": 0.7779567837715149,
            "median": 0.6023842692375183,
            "minimum": 0.1573515683412552,
            "n": 249,
            "p10": 0.4326857924461365,
            "p90": 0.7278945446014404
          },
          "selected_track_evidence_counts": {
            "accepted_cases_without_selected_track_evidence": 0,
            "legacy_retained_cases_excluded_from_new_track_evidence": 445,
            "selected_tracks": 346,
            "selected_tracks_with_identity_conflict": 0,
            "selected_tracks_with_target_template": 249,
            "selected_tracks_without_target_template": 97
          },
          "shot_decision_reason_counts": {
            "joint_selection": {
              "ASD_MODELS_DISAGREE": 2
            },
            "light_asd": {
              "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 135,
              "ASD_ACTIVE_TRACK": 714,
              "INSUFFICIENT_ACTIVE_FRACTION": 52,
              "MULTIPLE_SPEAKERS_AMBIGUOUS": 42,
              "NO_CONFIDENT_ACTIVE_SPEAKER": 428
            },
            "talknet": {
              "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 132,
              "ASD_ACTIVE_TRACK": 700,
              "INSUFFICIENT_ACTIVE_FRACTION": 62,
              "MULTIPLE_SPEAKERS_AMBIGUOUS": 21,
              "NO_CONFIDENT_ACTIVE_SPEAKER": 456
            }
          },
          "shot_top_track_margin_distributions": {
            "light_asd": {
              "maximum": 4.780644648260884,
              "median": 1.1812788794438045,
              "minimum": 4.869516457717271e-05,
              "n": 861,
              "p10": 0.15876868308759207,
              "p90": 3.0104127834051972
            },
            "talknet": {
              "maximum": 7.445816836573081,
              "median": 1.8684753921282078,
              "minimum": 0.0007451948545434961,
              "n": 861,
              "p10": 0.26156220183922696,
              "p90": 4.741409953547157
            }
          },
          "split": "validation"
        }
      ],
      "split": "validation",
      "standard_usable_track_observed": 1074,
      "talknet": {
        "candidate_acceptance_without_current_media": 0,
        "reason_counts": {
          "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 45,
          "ASD_ACTIVE_TRACK": 682,
          "CROSS_SHOT_IDENTITY_AMBIGUOUS": 14,
          "INSUFFICIENT_ACTIVE_FRACTION": 7,
          "MISSING_VIDEO": 1,
          "MULTIPLE_SPEAKERS_AMBIGUOUS": 19,
          "NO_CONFIDENT_ACTIVE_SPEAKER": 307,
          "NO_STABLE_TRACK": 34
        },
        "retained_original": 333,
        "retention_rate": 0.748314606741573,
        "route_counts": {
          "unspecified": 1109
        }
      }
    }
  ],
  "matching_accuracy_status": "not_estimable",
  "newly_accepted_correctness_status": "not_estimable",
  "reason": "No independent human matching/speaking annotations received",
  "reliable_coverage_status": "not_estimable",
  "true_target_invisibility_status": "not_estimable"
}
```

## 已有 Validation 诊断子集：同步与身份细分

复用已签名的 81 例历史 Validation 诊断，来自 1109 条完整队列中的选定子集；其中包括 55 例旧 V2 新增、2 例已接受样本的裁剪改变及其余盲审对照。选择依赖旧方法结果和审核分层，不是随机或完整队列；不能将该子集的同步、恢复、一致性或质量比例外推到全部 Validation。本轮未重新运行旧 matcher，原始档案与来源哈希见 VISUAL_FEATURE_MANIFEST.json。

| 旧 V0 接受 | 旧 V2 接受 | 新 combined 接受 | 子集话语数 |
| --- | --- | --- | --- |
| False | False | False | 3 |
| False | False | True | 9 |
| False | True | False | 10 |
| False | True | True | 45 |
| True | True | True | 14 |

| 旧 arm | 旧轨迹决策 | 新 combined 接受 | 轨迹数 | 涉及话语 | 旧 sync 中位数 | sync<.10 | .10≤sync<.15 | sync≥.15 | sync未定义 | target cosine中位数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | ACCEPTED | True | 15 | 14 | 0.404 | 0 | 0 | 15 | 0 | 0.638 |
| v0 | INSUFFICIENT_AUDIOVISUAL_SYNC | False | 10 | 10 | 0.121 | 0 | 10 | 0 | 0 | 0.596 |
| v0 | INSUFFICIENT_AUDIOVISUAL_SYNC | True | 52 | 50 | 0.126 | 5 | 47 | 0 | 0 | 0.631 |
| v0 | ROLE_MOTION_AND_SYNC_VERIFIED | True | 1 | 1 | 0.294 | 0 | 0 | 1 | 0 | 0.571 |
| v0 | ROLE_NOT_VERIFIED | False | 9 | 7 | 0.138 | 4 | 1 | 4 | 0 | 0.203 |
| v0 | ROLE_NOT_VERIFIED | True | 65 | 30 | 0.261 | 17 | 4 | 42 | 2 | 0.205 |
| v2 | ACCEPTED | False | 10 | 10 | 0.121 | 0 | 10 | 0 | 0 | 0.596 |
| v2 | ACCEPTED | True | 62 | 59 | 0.133 | 0 | 47 | 15 | 0 | 0.636 |
| v2 | INSUFFICIENT_AUDIOVISUAL_SYNC | True | 5 | 5 | -0.006 | 5 | 0 | 0 | 0 | 0.610 |
| v2 | ROLE_MOTION_AND_SYNC_VERIFIED | True | 1 | 1 | 0.294 | 0 | 0 | 1 | 0 | 0.571 |
| v2 | ROLE_NOT_VERIFIED | False | 9 | 7 | 0.138 | 4 | 1 | 4 | 0 | 0.203 |
| v2 | ROLE_NOT_VERIFIED | True | 65 | 30 | 0.261 | 17 | 4 | 42 | 2 | 0.205 |

这些是历史 8 Hz matcher 轨迹事件：同一句可贡献多条轨迹和决策，各行涉及话语数相互重叠，不能跨行相加当作人数/独立样本。旧 sync 分数和 target cosine 只是机器诊断，不是同步真值或身份正确率。历史 lag 单位是 8 Hz 帧（秒=帧/8），记录过旧 lag 不等于本轮建模了时间 offset 或已纠正同步。没有当前人工真值，子集匹配准确率仍不可估计。

ASD raw logit 不等于概率或匹配正确率；本轮未建模时间 offset，拒绝码不能作为真实同步失败证据。缺 target 模板的候选没有目标正向身份确认，需在盲审中特别记录误认正在说话他人的风险。

盲审应独立判断是否跟踪到当前说话人、说话期间脸部是否可见、轨迹是否切到他人以及 DenseFace 输入质量，并区分原共同 mask 与新加入样本。自动一致性只能帮助安排审阅层次，不能充当人工真值。

缺媒体可由文件和解码证据确认。除有直接证据的缺媒体外，拒绝原因代码只代表算法的观测结果，不能证明该话语真实不可恢复、说话人始终不可见或候选一定是错人；这些结论需要人工审阅。

检测/跟踪候选包络只描述当前方法观测到的范围，不是实际可恢复性的严格上界：模型可能漏检，观测轨迹也可能属于他人。真实可恢复上限仍未知。可靠覆盖还要求人工确认说话人与脸的匹配及下游特征有效性；本轮人工审阅未完成时，可靠覆盖保持未评估。
