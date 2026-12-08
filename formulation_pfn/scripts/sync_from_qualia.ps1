param(
    [switch]$IncludeCheckpoints
)
$ErrorActionPreference = "Stop"
if ($IncludeCheckpoints) {
    python E:\FormulationPFN\scripts\sync_from_qualia.py --include-checkpoints
} else {
    python E:\FormulationPFN\scripts\sync_from_qualia.py
}
