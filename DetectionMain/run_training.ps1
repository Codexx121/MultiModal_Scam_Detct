$env:HF_TOKEN=""  # Set your Hugging Face token here or via env var
& "D:/ScamDetectProj/Scam/Scripts/Activate.ps1"
Set-Location D:/ScamDetectProj/DetectionMain
python -u -m src.train 2>&1 | Tee-Object -FilePath D:/Temp/scam_detection/training_output.txt
