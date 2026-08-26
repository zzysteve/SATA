# Windows BVH Export

Complete AniMo's official preparation through the MS2/MANIS export before
starting this stage. SATA does not redistribute or document that upstream
process.

This stage was reproduced with:

- Windows;
- Blender 3.6.23;
- AniMo commit `23832d15fe9475a97689619ee95c925c64d24842`; and
- cobra-tools commit `1bf6a91c433058080c18bc316f2f4c74ccf8d622`.

Follow AniMo's cobra-tools setup, check out the pinned cobra-tools commit, and
apply the compatibility patch:

```powershell
git -C D:\path\to\cobra-tools checkout 1bf6a91c433058080c18bc316f2f4c74ccf8d622
git -C D:\path\to\cobra-tools apply D:\path\to\AT-AniMo4D\01_windows_export\cobra_logging.patch
```

Edit these paths at the top of `export_bvh.py`:

```python
input_root = r"D:\path\to\animo_ms2_manis"
output_root = r"D:\path\to\sata_raw_bvh"
path_to_cobra_tools = r"D:\path\to\cobra-tools"
```

Open `export_bvh.py` in Blender's Scripting workspace and select **Run
Script**. The script changes AniMo's export target from JSON positions to BVH:

1. `def_c_root_joint` becomes the exported root;
2. bones outside that root's subtree are removed;
3. each selected action is baked and exported as BVH; and
4. non-empty BVHs are stored in validated ZIP archives.

Run one input directory first. After confirming that its archive contains
readable BVHs, process the complete input root and copy the ZIP archives back
to Ubuntu.
