# CNN-Car-Object-Detection recovery

The notebook converts car bounding boxes to YOLO labels, splits images and trains Ultralytics detectors. The CSV and YAML alone cannot reproduce an image run.

## Source record for 2026-12-23

[CNN-Car-Object-Detection](https://github.com/Rohitk69992/CNN-Car-Object-Detection) on `main` at `5a3d90cc371c88c853e39b32201ea0a000c537f1` is the inspected source before this guide. Source date 2026-10-07T17:15:54+05:30. A commit identifies source, not a last known passing build.

The audit used the remote tree. A corresponding working Git checkout was not verified. Private runtime settings and local-only progress remain unknown.

## Fresh Windows checkout

Install Git for Windows and PowerShell. Authenticate with an authorized account using Git Credential Manager. Install Python with the Windows launcher. Use 3.11 as a reconstruction baseline unless the project manifest specifies otherwise. Start in a new parent directory. Review storage and network requirements before fetching a full clone. Stop after any failed command.

```powershell
$source = "5a3d90cc371c88c853e39b32201ea0a000c537f1"
git clone --branch main https://github.com/Rohitk69992/CNN-Car-Object-Detection.git CNN-Car-Object-Detection
if ($LASTEXITCODE) { throw "Clone failed" }
Set-Location CNN-Car-Object-Detection
git switch -c recovery-$($source.Substring(0,8)) $source
if ($LASTEXITCODE -or (git rev-parse HEAD) -ne $source) { throw "Source check failed" }
git status --short
```

## Dependencies and private inputs

GitHub language inventory includes Jupyter Notebook. No complete version lock was identified. Do not commit recovered settings or data. Use a separate encrypted store for irreplaceable inputs. No external backup ID or validated restore was established.

Restore the original training images and any run folders, label exports and best/last weights. The notebook contains machine-specific paths. In a disposable notebook copy point CSV_path at the tracked bounding box CSV, map the image directory and rebuild dataset.yaml for that copy. Check the 20% validation split with random_state 27. Inspect all cells before executing any downloads or training. No lockfile or verified optimizer checkpoint was found.

## Rebuild the environment

Work in a new checkout. Review package scripts before installation. Use the same PowerShell session for the checks below.

```powershell
py -3.11 -m venv .recovery-venv
. .\.recovery-venv\Scripts\Activate.ps1
python -m pip install jupyter ultralytics torch torchvision opencv-python pandas matplotlib seaborn scikit-learn
```

## Checks and startup

Run checks first.

```powershell
python -m pip check
Get-Item dataset.yaml, "train_solution_bounding_boxes (1).csv"
```

Continue with the following commands after resolving the prerequisites above.

```powershell
python -m jupyter notebook car-object-detection.ipynb
```

## Next development task

Overlay one converted label on the matching original image and check the class index and normalized bounds before rerunning a training cell.

## Verification and troubleshooting

PARTIALLY VERIFIED. The default branch, source object, tracked paths and available implementation were inspected. Runtime behavior and the last fully working state are unverified. All other installation, service, data recovery and test steps are DOCUMENTED BUT NOT EXECUTED. If a file is missing, compare git ls-tree -r --name-only HEAD with the expected path and check the private manifest. On version conflicts, compare the active runtime and dependency pins before changing any lockfile. Preserve the failing copy and diagnostic output privately.
