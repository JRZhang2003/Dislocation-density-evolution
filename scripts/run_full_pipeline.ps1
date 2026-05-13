param(
    [int]$NumSamples = 200000,
    [string]$DatasetPath = "artifacts/datasets/dislocation_velocity.npz",
    [string]$RunDir = "artifacts/runs/base",
    [string]$Config = "configs/default_config.json"
)

$ErrorActionPreference = "Stop"

Write-Host "[1/3] Generate dataset..."
python main.py generate --num-samples $NumSamples --output $DatasetPath

Write-Host "[2/3] Train model..."
python main.py train --dataset-path $DatasetPath --output-dir $RunDir --config $Config

Write-Host "[3/3] Evaluate model..."
python main.py evaluate --dataset-path $DatasetPath --checkpoint "$RunDir/best_model.pt"

Write-Host "Pipeline completed."

