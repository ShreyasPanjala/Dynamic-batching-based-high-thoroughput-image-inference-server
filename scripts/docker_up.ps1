param(
    [string]$Profile = ""
)
$ErrorActionPreference = "Stop"
if ($Profile) {
    docker compose --profile $Profile up --build
} else {
    docker compose up --build
}
