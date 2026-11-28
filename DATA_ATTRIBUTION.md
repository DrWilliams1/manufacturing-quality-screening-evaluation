# Dataset attribution

McCann, M. & Johnston, A. (2008). **SECOM** [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305.

- Official page: https://archive.ics.uci.edu/dataset/179/secom
- Original archive: https://archive.ics.uci.edu/static/public/179/secom.zip
- License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
- Original archive SHA-256: `eea568baf3c2229096d7d294cf0b096b5502bd96d92c0b80a65b84714059be8e`

`data/secom.zip` is the unmodified official archive. It includes `secom.data`, `secom_labels.data`, and `secom.names`. The source's public documentation says 591 features, but the measurement file contains **590 columns**, verified across all 1,567 rows. The separate label file contains the +1 (fail) / -1 (pass) test outcome and quoted timestamp.

The notebook maps labels, parses clock times, performs train-only feature preparation, fits comparison models, and exports derived metrics and predictions. These are additions; the source files are unchanged. Source measurements have anonymous feature indices, and measurement-availability timing and timezone are undocumented. No endorsement by the dataset authors or UCI is implied.
