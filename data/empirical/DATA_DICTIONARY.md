# Experimental data dictionary

Sixty participants each completed 30 balloons under reward maximization (A) and 30 under burst minimization (B). The files provide trial records, model inputs and participant-level session and earnings measures.

## trials.csv

| Field | Definition |
| --- | --- |
| participant_id | Numerical study index (1–60), shared across conditions. |
| condition | A: reward maximization; B: burst minimization. |
| trial_index | Chronological balloon index within condition (1–30). |
| pumps_raw | Number of attempted pumps, including the burst-producing attempt where applicable. |
| outcome_raw | 0: burst; 1: voluntary cash-out. |

The file contains 3,600 rows in chronological order within each participant and condition.

## condition_A.csv and condition_B.csv

Each file contains 1,800 rows and retains the indices and row order used for model fitting.

| Field | Definition |
| --- | --- |
| subjID | Model index (1–60 in A; 61–120 in B). |
| pumps | Number of attempted pumps, as in trials.csv. |
| explosion | 1: burst; 0: voluntary cash-out. |

For condition B, the model index equals the study index plus 60. The participant-level burst and cash-out counts agree with the trial records. Session sequence is supplied separately in `session_order.csv`.

## session_order.csv

One row per participant. `participant_id` is the study index used in `trials.csv`. The field `sequence_code` records the session order (1 = AB, 2 = BA), and `sequence` gives its readable label. There are 30 participants in each sequence. `bursts_A`, `bursts_B`, `cashouts_A` and `cashouts_B` give the outcome counts for each condition. The burst and cash-out counts sum to 30 per participant and condition.

## earnings.csv

One row per participant. `earnings_A` and `earnings_B` contain the recorded condition totals in Iranian rials. We calculate the paired earnings contrast directly from these monetary records.
