#$targetPath = "./CoquiFrog_testing/NoCoqui"
#$targetPath = "./CoquiFrog_training/NoCoqui"
#$targetPath = "./CoquiFrog_testing/CoquiPresent"
$targetPath = "./CoquiFrog_training/CoquiPresent"

Get-ChildItem -Path $targetPath -Filter "*.wav" | ForEach-Object {
    # Generate the output file name (e.g., input_pcm32.wav)
    $outName = Join-Path $_.DirectoryName "$($_.BaseName)_pcm32.wav"
    
    # -c:a pcm_s32le forces lossless 32-bit Signed Integer PCM
    ffmpeg -i $_.FullName -c:a pcm_s32le $outName -y
    
    # 3. ONLY delete the original file if FFmpeg succeeded (Exit Code 0)
    if ($LASTEXITCODE -eq 0) {
        Remove-Item $_.FullName -Force
        Write-Host "Successfully replaced original file." -ForegroundColor Green
    } else {
        Write-Warning "Conversion failed for $($_.Name). Original file preserved."
    }
}