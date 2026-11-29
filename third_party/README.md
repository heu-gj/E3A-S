# Third-party source

E3A-S includes the VGGT-Ω source used by its RGB geometry backbone in
`third_party/vggt-omega/`. The snapshot includes the two E3A integration
changes documented in `patches/vggt-omega/`. See the
[upstream license](vggt-omega/LICENSE) for the terms covering that source.
The standalone VGGT-Ω demo videos are available from the upstream project.

Install the included backbone from the repository root:

```bash
python -m pip install -e third_party/vggt-omega
```

EntitySAM, SAM 3 and VidEoMT can be kept as local research references for
offline annotation and comparisons. E3A-S's model and training entry points
use VGGT-Ω directly.
