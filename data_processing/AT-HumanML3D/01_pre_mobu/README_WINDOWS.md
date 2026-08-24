# AT-HumanML3D Windows Stage

Run these commands in PowerShell from a bundle created by
`build_windows_bundle.py`. The bundle preserves the Ubuntu input under
`input_bvh` and writes all temporary files under `work`.

Clone the pinned SAME revision:

```powershell
git clone https://github.com/sunny-Codes/SAME.git D:\path\to\SAME
git -C D:\path\to\SAME checkout 61fac8acad125106fe536d976ee6a2402351f229
```

```powershell
$BUNDLE = (Get-Location).Path
$PYTHON = "python"
$SAME = "D:\path\to\SAME"
$SAME_DATA = "$SAME\data"
$MOBUPY = "C:\Program Files\Autodesk\MotionBuilder 2023\bin\x64\mobupy.exe"
```

If `python` is not available in the non-interactive PowerShell environment,
set `$PYTHON` to the absolute path of a CPython executable, for example
`C:\path\to\python.exe`.

Download SAME's official training data from the
[SAME README](https://github.com/sunny-Codes/SAME#pretrained-model-and-dataset).
The commands below use its `train` and `test` character directories.
MotionBuilder 2023 may fail to export BVH files when the output path contains
non-ASCII characters. If needed, expose `SAME\data` through an ASCII-only
junction:

```powershell
cmd /c mklink /J D:\sata_mobu_data "$SAME\data"
$SAME_DATA = "D:\sata_mobu_data"
```

## 1. Prepare the BVHs

```powershell
Copy-Item "$BUNDLE\input_bvh\*.bvh" "$BUNDLE\work\processed_bvh\"

& $PYTHON "$BUNDLE\scripts\batch_process_bvh2mobu.py" `
  --dir "$BUNDLE\work\processed_bvh" `
  --mapping "$BUNDLE\scripts\mapping_amass_mobu.csv" `
  --no-backup

& $PYTHON "$BUNDLE\scripts\normalize_first_tpose.py" `
  --dir "$BUNDLE\work\processed_bvh" `
  --no-backup

& $PYTHON "$BUNDLE\scripts\copy_bvh_to_prod.py" `
  --source-dir "$BUNDLE\work\processed_bvh" `
  --splits-dir "$BUNDLE\splits" `
  --dest-dir "$BUNDLE\work\prod"
```

These are SATA-specific steps. They remove hand channels, map AMASS joint names
to SAME/MotionBuilder names, normalize the first frame to a grounded T-pose,
and group the motions by split.

## 2. Stage the SAME datasets

SAME's character datasets must already contain both `character/bvh` and
`character/joint_pos`. Create `joint_pos` with SAME's official
`preprocess/skel_list.py` as described in the SAME README.

```powershell
$SPLITS = @("train", "val", "test")

foreach ($split in $SPLITS) {
  $character = if ($split -eq "test") { "test" } else { "train" }
  & $PYTHON "$BUNDLE\scripts\stage_mobu_dataset.py" `
    --same-data-dir "$SAME_DATA" `
    --split-source "$BUNDLE\work\prod" `
    --split $split `
    --dataset-name "AT-HumanML3D_mobu_$split" `
    --character-dataset $character
}
```

## 3. Run SAME's MotionBuilder retargeting

The bundle does not include SAME's `mobu_retarget.py`. The following command
creates a runtime copy with `batch_size=3`, `iter_num=2`,
`merge_skel=False`, and `fresh_start=True`:

```powershell
foreach ($split in $SPLITS) {
  & $PYTHON "$BUNDLE\scripts\configure_mobu_retarget.py" `
    --source "$SAME\src\mobu_script\mobu_retarget.py" `
    --output "$BUNDLE\work\mobu_$split.py" `
    --same-data-dir "$SAME_DATA" `
    --dataset-name "AT-HumanML3D_mobu_$split"

  & $MOBUPY "$BUNDLE\work\mobu_$split.py"
}
```

The generated runner can also be opened in MotionBuilder's Python Editor. If a
run is interrupted, create a new runner path and add `--resume`.

## 4. Return the complete datasets to Ubuntu

```powershell
foreach ($split in $SPLITS) {
  $name = "AT-HumanML3D_mobu_$split"
  Copy-Item "$SAME_DATA\$name" "$BUNDLE\return_to_ubuntu\$name" -Recurse
}
```

Copy the entire `return_to_ubuntu` directory back to Ubuntu. Each returned
dataset must include `character`, source BVHs, retargeted `result` BVHs, and
SAME's `fileList.txt`, `character.txt`, and `pair.txt`.
