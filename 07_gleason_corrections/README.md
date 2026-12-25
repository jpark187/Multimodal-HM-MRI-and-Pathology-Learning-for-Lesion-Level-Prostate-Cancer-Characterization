# 07 Gleason corrections

Two tumors recorded as 3+4 in the label sheet are 4+3 on the slides and in the tile table. The
correction is applied automatically by `08_teacher_pcgrade/configs/labels.yaml` (`overrides`), in
`prepare_data.py`'s `tumors` step. The record of the corrections (tumor IDs and reason) is kept on
the cluster with the label tables, not in this repository.
