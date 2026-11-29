# Experimental trial data

The experiment includes 60 participants, each completing 30 balloons under
reward maximization (A) and 30 under burst minimization (B). These files
contain the trial records and the condition-specific inputs used for modeling.

## trials.csv

| Field | Definition |
| --- | --- |
| participant_id | Numerical study index (1–60), shared across conditions. |
| condition | A: reward maximization; B: burst minimization. |
| trial_index | Chronological balloon index within condition (1–30). |
| pumps_raw | Number of attempted pumps, including the burst-producing attempt where applicable. |
| outcome_raw | 0: burst; 1: voluntary cash-out. |

The 3,600 rows retain the original order and all five scientific fields.
Administrative source-file and spreadsheet-row references are excluded.

## condition_A.csv and condition_B.csv

Each file contains 1,800 rows with the following fields. We retain the model
inputs byte for byte, including their original model indices and row order.

| Field | Definition |
| --- | --- |
| subjID | Model index (1–60 in A; 61–120 in B). |
| pumps | Number of attempted pumps, as in trials.csv. |
| explosion | 1: burst; 0: voluntary cash-out. |

The archived model index in B equals the trial-table study index plus 60.
The ordered trials and burst counts agree with the archived study inputs.
The trial files do not independently establish the session sequence or the
original task threshold rule. The index correspondence is not an independent
verification of participant identity.

## session_order.csv

One row per participant. `participant_id` is the study index used in trials.csv.
`sequence_code` is the original order code (1 = AB, 2 = BA); `sequence` is its
readable label. There are 30 participants in each sequence. `bursts_A`,
`bursts_B`, `cashouts_A` and `cashouts_B` are the recorded counts for each
condition. Each pair of counts sums to 30. All 120 pairs of counts agree with
the trial table.

## earnings.csv

One row per participant. `earnings_A` and `earnings_B` contain the recorded
condition totals in Iranian rials, as reported in the study. They are the
original monetary records, not sums reconstructed from the trial table. The
trial-level payout rule and the original threshold schedule have not been
independently verified. We retain the reported monetary values without
alteration. The workbook itself and its administrative metadata are not
included.
