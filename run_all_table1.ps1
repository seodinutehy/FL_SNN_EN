$ErrorActionPreference = "Stop"

$configs = @(
    @{ N = 1; P = 1 },
    @{ N = 5; P = 5 },
    @{ N = 10; P = 2 },
    @{ N = 20; P = 5 },
    @{ N = 100; P = 10 },
    @{ N = 150; P = 15 },
    @{ N = 200; P = 20 }
)

$common = "--model VGG9 --optimizer SGD --bs 32 --local_bs 32 --lr 0.1 --lr_reduce 5 --epochs 100 --local_ep 2 --eval_every 1 --gpu 0 --straggler_prob 0.0 --grad_noise_stdev 0.0"

function Run-Job {
    param(
        [string]$Dataset,
        [int]$NumClasses,
        [int]$N,
        [int]$P,
        [string]$Mode,
        [string]$IidFlag,
        [string]$ExtraArgs
    )

    $frac = [double]$P / [double]$N
    $iidTag = if ($IidFlag -eq "--iid") { "iid" } else { "noniid" }
    $resultDir = "results_table1\$Dataset\$Mode\$iidTag\${N}_${P}"

    $cmd = "python main_fed.py --dataset $Dataset --num_classes $NumClasses --num_users $N --frac $frac $common $IidFlag $ExtraArgs --result_dir $resultDir"
    Write-Host $cmd
    Invoke-Expression $cmd
}

foreach ($cfg in $configs) {
    foreach ($dataset in @(@{Name="CIFAR10"; Classes=10}, @{Name="CIFAR100"; Classes=100})) {
        foreach ($iidFlag in @("--iid", "")) {
            Run-Job -Dataset $dataset.Name -NumClasses $dataset.Classes -N $cfg.N -P $cfg.P -Mode "ann" -IidFlag $iidFlag -ExtraArgs ""
            Run-Job -Dataset $dataset.Name -NumClasses $dataset.Classes -N $cfg.N -P $cfg.P -Mode "snn" -IidFlag $iidFlag -ExtraArgs "--snn --timesteps 20"
        }
    }
}
