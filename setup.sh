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
trap 'exit 143' TERM

while read -r chunk size archive_hash expected_inventory; do
    target="$data_dir/$chunk"
    if [[ -e "$target" || -L "$target" ]]; then
        if [[ -d "$target" && $(inventory_hash "$data_dir" "$chunk") == "$expected_inventory" ]]; then
            printf '%s already present\n' "$chunk"
            continue
        fi
        fail "$target differs from the release. Move it aside before retrying."
    fi

    archive="$data_dir/.$chunk.zip.part"
    downloaded_size=0
    if [[ -e "$archive" || -L "$archive" ]]; then
        [[ -f "$archive" && ! -L "$archive" ]] || fail "Unexpected archive path: $archive"
        downloaded_size=$(stat "${size_format[@]}" "$archive")
    fi
    if (( downloaded_size < size )); then
        printf 'Downloading %s\n' "$chunk"
        curl --fail --location --retry 3 --connect-timeout 20 --continue-at - \
            --output "$archive" "$base_url/$chunk.zip?download=true" </dev/null ||
            fail 'Download failed. Run the script again to resume.'
        downloaded_size=$(stat "${size_format[@]}" "$archive")
    fi
    if (( downloaded_size != size )); then
        if (( downloaded_size > size )); then
            rm -- "$archive"
        fi
        fail "Unexpected download size for $chunk. Run the script again to retry."
    fi

    printf 'Verifying %s\n' "$chunk"
    if [[ $("${sha256[@]}" < "$archive" | awk '{print $1}') != "$archive_hash" ]]; then
        rm -- "$archive"
        fail "Invalid archive for $chunk. Run the script again to download it afresh."
    fi

    printf 'Extracting %s\n' "$chunk"
    staging_dir=$(mktemp -d "$data_dir/.$chunk.XXXXXXXX")
    unzip -q "$archive" -d "$staging_dir" </dev/null
    [[ $(inventory_hash "$staging_dir" "$chunk") == "$expected_inventory" ]] ||
        fail "Unexpected extracted files for $chunk"
    mv -- "$staging_dir/$chunk" "$data_dir/"
    rm -- "$archive"
    rmdir -- "$staging_dir"
    staging_dir=''
done <<'CHUNKS'
Chunk_1 8731252405 b7f18b77ca5980e36d536344995bcfaffd4cbe6b84fe43ca443ea20c26547e30 ca5f8cd0aeaa0bd018d81c55559492584521a0f52bdafcf8a517c98a779d8eb6
Chunk_2 9054474112 8a3f1272e3cce07cc7d9171e68311816aae4c13e70d010d1f0a2ec084abc3c45 0868063f07744a2c14fdb49d33e52f699259082a54de8772674ea0356135ee0f
Chunk_3 9412088454 09f959b9ea2d98087ba84e8d356c7833bbc0a8b39de7f1878cf592caa48de636 4cbdc76878205e2b198e2d135372ca23a8b1e34bfcd522263f10b45278dac0e9
Chunk_4 9490564706 36a71a1aa2b4d78070ef6ed4edb1422f6d79362a88857423fa01ad8d6b2996c7 5991a0f67216806ae76587e13db3b49bbcca6627613d0f91d2f5e01449601763
Chunk_5 9812054419 8073883bff6d2c3159f24b9a82c259de729a5f7b2ff5da667104d6b5bcde8dd4 e903d0a7b79b3f95ff99a0847adf81d5a727ac86a9893b469d25fe03b3cb8528
Chunk_6 9526597274 355024fb361a8b50f6925a037d12d2e6f90934d8ed056dfff5e131c82889c497 7ec08342f21fb6c4655570baff78b70ea14a8c7b3970189e984fc7e452d7ed06
Chunk_7 9286503359 bc41711118d70eb924a417fa5f5f4856bb3e20833680d374aaec4b27683ab865 6742542a1f9f60c37092c591d91409b525a5f220f5c3bc37c76b861738b6ac3a
Chunk_8 9634728776 3b7dd599681895815c8666838df580d37ae408a72bdc1fabe72e3e276ec8c323 aaee6ce18fd8061d1d526b3ee103a52c3606a9a7d1fb1ca900749cb3d6ab6490
Chunk_9 9773161870 f7012bf0b16f2cda8385c87e3556f92c940ea451d8b809683ccf1b31828987f6 d50d1573f816eb9439d433403119f5afbdcdcc443f0eeca8483162cb16ea0025
Chunk_10 9901342289 83228bc8ae378561e4bf8b5afdab35a55611fa5961c34a32891b848a2c98044d 4d76002536f666c4aed5542f6e75aaddb5fca72623be4d52c2278b8c659981b0
CHUNKS
