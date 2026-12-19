
$wavFiles = Get-ChildItem -Path "./rawdata/faucetoff" -Filter "*.wav" -File

foreach ($file in $wavFiles) {
    # 1. Print the current file name
    Write-Host "Working on: $($file.Name)"
    
    # 2. Run your specific action using the full file path ($file.FullName)
    #$subtaskOutput = & ffmpeg -i $($file.FullName) -t 30 -c:a copy ./testing/fauceton/$($file.Name)
    $subtaskOutput = & ffmpeg -i $($file.FullName) -ss 30 -c:a copy ./training/faucetoff/$($file.Name)
    Write-Host $subtaskOutput
}
