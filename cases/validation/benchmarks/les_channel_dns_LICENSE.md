# Licence of the channel reference tables

`les_channel_dns_profile.csv`, `les_channel_dns_reference.csv`, `les_channel_dns_spectra.csv` and `les_channel_dns_wall.csv` are derived from one snapshot of the
Johns Hopkins channel-flow DNS at Re_tau 1000 (box 8 pi x 2 x 3 pi, 2048 x 512 x 1536 nodes), in the copy distributed by BLASTNet
(https://www.kaggle.com/datasets/blastnet/channelflow-dns-Re1000-seq-p1, snapshot id0001).

**These four files are licensed under CC BY-NC-SA 4.0** (https://creativecommons.org/licenses/by-nc-sa/4.0/), the licence of the BLASTNet copy, and are **not** covered by the MIT
licence of the rest of this repository: use with attribution, non-commercial, derivatives under the same licence. The original source states ODC-By; the stricter licence of the copy
is applied here because the tables were made from it. The raw and the filtered velocity fields are not in the repository.

Attribution: Graham, J. et al., "A web services accessible database of turbulent channel flow and its use for testing a new integral wall model for LES",
J. Turbulence 17 (2016), doi:10.1080/14685248.2015.1088656; Johns Hopkins Turbulence Databases; BLASTNet.

The script `les_channel_dns.py` (MIT) only reads them; the statistics a run computes from its own simulation are not derived from the data.
