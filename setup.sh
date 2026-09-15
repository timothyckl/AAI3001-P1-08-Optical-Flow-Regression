#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

case ${1:-} in
    -h|--help)
        printf 'Usage: bash setup.sh\nDownload and extract all ten comma2k19 chunks into data/comma2k19/ (about 95 GB to download).\n'
        exit 0
        ;;
esac
[[ $# -eq 0 ]] || fail 'Usage: bash setup.sh'

for tool in curl unzip; do
    command -v "$tool" >/dev/null || fail "Required command: $tool"
done

if command -v sha256sum >/dev/null; then
    sha256=(sha256sum)
else
    command -v shasum >/dev/null || fail 'Required command: sha256sum or shasum'
    sha256=(shasum -a 256)
fi

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
data_dir="$script_dir/data/comma2k19"
base_url='https://huggingface.co/datasets/commaai/comma2k19/resolve/4bff77c7254c654c28d4c2726186b4e825adccee/raw_data'

# GNU and BSD stat use different format options.
if stat -c '%s' "$script_dir" >/dev/null 2>&1; then
    size_format=(-c '%s')
    inventory_format=(-c $'%n\t%s')
else
    size_format=(-f '%z')
    inventory_format=(-f $'%N\t%z')
fi

inventory_hash() (
    cd -- "$1" || exit 1
    find "$2" -type f ! -name '.DS_Store' -exec stat "${inventory_format[@]}" {} + |
        sort | "${sha256[@]}" | awk '{print $1}'
)

mkdir -p -- "$data_dir"
lock_dir="$data_dir/.setup.lock"
staging_dir=''
mkdir -- "$lock_dir" 2>/dev/null || fail "Could not acquire the setup lock at $lock_dir"

cleanup() {
    if [[ -n "$staging_dir" ]]; then
        rm -rf -- "$staging_dir"
    fi
    rmdir -- "$lock_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
