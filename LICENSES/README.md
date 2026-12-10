# Licence texts

For legal review. These files are verbatim copies of upstream licence files, fetched on 2026-12-07
and not edited. They cover the third-party components of the macOS arm64 release binary: the Bun
runtime that `bun build --compile` embeds (and the libraries Bun links into it) and the llama.cpp
engine. THIRD_PARTY_NOTICES.md says which component each file belongs to.

`bun oss/licenses.ts` checks that every file below exists and has the listed sha256, and that this
folder holds no file the table does not list. picohttpparser-LICENSE-header.txt is lines 1-25 of
the source file, which hold its licence. libbase64-LICENSE.txt was taken from the upstream default
branch: the upstream commit of the copy inside Bun is not identified.

One file is not a single upstream file: llama.cpp-vendored-THIRD_PARTY_NOTICES.txt is the
THIRD_PARTY_NOTICES file that the llama.cpp runtime builder (scripts/build-llama-runtime.ts,
scripts/build-llama-slot-ckpt.ts) writes into every runtime archive. It reproduces, unedited, the
licence files and licence headers of the code llama.cpp vendors (cpp-httplib, nlohmann/json,
stb_image, miniaudio, subprocess.h, base64.hpp, SHA-1, sha256, rotate-bits, xxHash, llamafile
sgemm, YaRN), each taken from the llama.cpp tree at the pinned commit. It is byte-identical inside
both runtime archives the macOS binary embeds (llama-b11146-slotckpt1, upstream commit 7fe450e, and
llama-v1.1.0-manthan1, upstream commit 1715275), and `bun oss/licenses.ts` fails when a committed
runtime archive carries a different THIRD_PARTY_NOTICES.

A second file is a collection, not a single upstream file: bun-node-fallbacks-LICENSES.txt
reproduces, unedited, the licence files of the 127 Node.js compatibility packages that Bun embeds
(src/node-fallbacks at the Bun tag), at the versions its bun.lock pins, each taken from the npm
registry tarball after checking the lockfile's integrity hash. Fetched on 2026-12-09.

| File | sha256 | Source URL |
|---|---|---|
| Apache-2.0.txt | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` | https://www.apache.org/licenses/LICENSE-2.0.txt |
| JavaScriptCore-COPYING.LIB.txt | `5094ecb9c9dcd0eadc34f3c11511d9b5535063032bc150164ecd1a5d5a445547` | https://raw.githubusercontent.com/oven-sh/WebKit/5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b/Source/JavaScriptCore/COPYING.LIB |
| bun-node-fallbacks-LICENSES.txt | `4d64f7057104adfaacf5b92708f2348db85b89475d6d29c470dea3fa614a4acd` | https://raw.githubusercontent.com/oven-sh/bun/0d9b296af33f2b851fcbf4df3e9ec89751734ba4/src/node-fallbacks/bun.lock (the versions; each text from that version's npm registry tarball) |
| esbuild-LICENSE.md | `b40ec5baec7bb34fa5b1c09521fa3cd52d5fad7adafed74932a2010d3612a681` | https://raw.githubusercontent.com/evanw/esbuild/v0.25.12/LICENSE.md |
| SPDX-MIT.txt | `b05785f9f18e6716bab63424b11454513b9943a222595b70411009202fc592b5` | https://raw.githubusercontent.com/spdx/license-list-data/main/text/MIT.txt |
| WebKit-LICENSE-APPLE.txt | `0b5d3a7cc325942567373b0ecd757d07c132e0ebd7c97bfc63f7e1a76094edb4` | https://raw.githubusercontent.com/oven-sh/WebKit/5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b/Source/WebCore/LICENSE-APPLE |
| WebKit-LICENSE-LGPL-2.1.txt | `f2b3bd09663381deb99721109d22b47af1213bb43007a8b56a06c6375c8050ce` | https://raw.githubusercontent.com/oven-sh/WebKit/5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b/Source/WebCore/LICENSE-LGPL-2.1 |
| WebKit-LICENSE-LGPL-2.txt | `7555fa34bc131a75ca56d65c40cc1ea8f9515d23e353d4c15d58573a042f7805` | https://raw.githubusercontent.com/oven-sh/WebKit/5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b/Source/WebCore/LICENSE-LGPL-2 |
| boringssl-LICENSE.txt | `827c8d8fc207c2392794eef9e00fe246f9f61fdcc132556c275be3dd8c3cd97f` | https://raw.githubusercontent.com/oven-sh/boringssl/0c5fce43b7ed5eb6001487ee48ac65766f5ddcd1/LICENSE |
| brotli-LICENSE.txt | `3d180008e36922a4e8daec11c34c7af264fed5962d07924aea928c38e8663c94` | https://raw.githubusercontent.com/google/brotli/v1.1.0/LICENSE |
| bun-LICENSE.md | `2c6160ec8fb853f7e8f97d9b249e756c9b0ac44860a68b6bf4f1b0bcbc5c3741` | https://raw.githubusercontent.com/oven-sh/bun/0d9b296af33f2b851fcbf4df3e9ec89751734ba4/LICENSE.md |
| bun-clap-LICENSE.txt | `88d9b4eb60579c191ec391ca04c16130572d7eedc4a86daa58bf28c6e14c9bcd` | https://raw.githubusercontent.com/oven-sh/bun/0d9b296af33f2b851fcbf4df3e9ec89751734ba4/src/clap/LICENSE |
| bun-usockets-LICENSE.txt | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` | https://raw.githubusercontent.com/oven-sh/bun/0d9b296af33f2b851fcbf4df3e9ec89751734ba4/packages/bun-usockets/LICENSE |
| bun-uws-LICENSE.txt | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` | https://raw.githubusercontent.com/oven-sh/bun/0d9b296af33f2b851fcbf4df3e9ec89751734ba4/packages/bun-uws/LICENSE |
| c-ares-LICENSE.md | `460f5e768fda3752ca2169a95df062578a10fb126bfd65f3b9b1a1bed2f84807` | https://raw.githubusercontent.com/c-ares/c-ares/3ac47ee46edd8ea40370222f91613fc16c434853/LICENSE.md |
| hdrhistogram-LICENSE.txt | `93a583ec58cd981232ec6fab797ff6f17f350c97b83ae0700b2d9350c91028af` | https://raw.githubusercontent.com/HdrHistogram/HdrHistogram_c/be60a9987ee48d0abf0d7b6a175bad8d6c1585d1/LICENSE.txt |
| highway-LICENSE.txt | `e340270d4f64384569a91d546acb5b094d69ce47f0c015db77abb74dc6f815af` | https://raw.githubusercontent.com/google/highway/2607d3b5b0113992fe84d3848859eae13b3b52c1/LICENSE |
| libarchive-COPYING.txt | `30e556b3959e3985d66efefec5eaac51d4995053caa1d3cffe6eb916f146f229` | https://raw.githubusercontent.com/libarchive/libarchive/ded82291ab41d5e355831b96b0e1ff49e24d8939/COPYING |
| libbase64-LICENSE.txt | `42871ad9f4e5e9255a4ec80b6c5ec9989bab6964693cf5fee6bb33f3afe39220` | https://raw.githubusercontent.com/aklomp/base64/master/LICENSE |
| libdeflate-COPYING.txt | `4ad69099cb4374836fd27583d9991e2838cd86b6e4666ab26b2d32582c91e73a` | https://raw.githubusercontent.com/ebiggers/libdeflate/c8c56a20f8f621e6a966b716b31f1dedab6a41e3/COPYING |
| libjpeg-turbo-LICENSE.md | `e10114e6e40f3d0311c401ca25245ac5ef459a43c20f976fd63f03e816f5741f` | https://raw.githubusercontent.com/libjpeg-turbo/libjpeg-turbo/e352b02f794f701407b39af08576035ba3360d60/LICENSE.md |
| libjpeg-turbo-README.ijg.txt | `75815e3bf6484201a3c3d17a1bbf10f2e8e3237f84df10a2357ea896db2a81d6` | https://raw.githubusercontent.com/libjpeg-turbo/libjpeg-turbo/e352b02f794f701407b39af08576035ba3360d60/README.ijg |
| libspng-LICENSE.txt | `0622b0794d0fecde47d743f1bb70a03e6fdf082be8e71f39de672ed995d96ff9` | https://raw.githubusercontent.com/randy408/libspng/fb768002d4288590083a476af628e51c3f1d47cd/LICENSE |
| libwebp-COPYING.txt | `5aec868f669e384a22372a4e8a1a6cd7d44c64cd451f960ca69cc170d1e13acf` | https://raw.githubusercontent.com/webmproject/libwebp/4fa21912338357f89e4fd51cf2368325b59e9bd9/COPYING |
| libwebp-PATENTS.txt | `cc3273e0694ea5896145e0677699b53471b03ea43021ddc50e7923fbb9f5023c` | https://raw.githubusercontent.com/webmproject/libwebp/4fa21912338357f89e4fd51cf2368325b59e9bd9/PATENTS |
| llama.cpp-LICENSE.txt | `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d` | https://raw.githubusercontent.com/ggml-org/llama.cpp/7fe450e19305b828c199d602c23a8337aaa1f03b/LICENSE |
| llama.cpp-vendored-THIRD_PARTY_NOTICES.txt | `f414a7cfdb708ebb696b33c46a62a093270b50bd35098cfdf387f490570f68ba` | https://github.com/ggml-org/llama.cpp/tree/7fe450e19305b828c199d602c23a8337aaa1f03b (vendor/, licenses/, common/ and ggml/ files named in the file; compiled by the runtime builder; same bytes at b1b770d90d94cad9e9ea5b993bdbc383a522fb28 and 171527522610996f5f0acf12334e185156ca8f44) |
| lol-html-LICENSE.txt | `e4ddaa9d7391bb9536fcb8c59b570a8b85a0bf6da54df5b3b26f098f6f99c9cc` | https://raw.githubusercontent.com/cloudflare/lol-html/77127cd2b8545998756e8d64e36ee2313c4bb312/LICENSE |
| ls-hpack-LICENSE.txt | `0490f9666828ad1b6b5503102e7ebbe491451b7174511f3b6255caa967caf955` | https://raw.githubusercontent.com/litespeedtech/ls-hpack/8905c024b6d052f083a3d11d0a169b3c2735c8a1/LICENSE |
| ls-qpack-LICENSE.txt | `6b1aded50331e34502c8d2b00238c6146b1a54314ce94a5c5feb5d340a6d00d6` | https://raw.githubusercontent.com/litespeedtech/ls-qpack/1e9c5b8e59f8161c54f168a570c8bfdc59ded0c3/LICENSE |
| lsquic-LICENSE.chrome.txt | `85d5dcb0d30ea89fa5922451957ff2a1a2c3c24f1ad2bb9ab23b5d6080763fc9` | https://raw.githubusercontent.com/litespeedtech/lsquic/3181911301b1aa4f54c1ed690901abc674ee08fb/LICENSE.chrome |
| lsquic-LICENSE.txt | `9bc22643b3ea2b55c547c83e332253d04ba3df4f26696091e6fa9f7a1ccc65ef` | https://raw.githubusercontent.com/litespeedtech/lsquic/3181911301b1aa4f54c1ed690901abc674ee08fb/LICENSE |
| mimalloc-LICENSE.txt | `82ade5d7d9b029044b5fbbc326207fc47c2d44ee4dd71e8a559c36d728217de9` | https://raw.githubusercontent.com/oven-sh/mimalloc/f15aecb94fc8096008bf87b90c53ed682026914a/LICENSE |
| picohttpparser-LICENSE-header.txt | `38a1881166cfd8b7e727bb1ad96996f7e96ce726ae4cea1dddf5d531503341d0` | lines 1-25 of https://raw.githubusercontent.com/h2o/picohttpparser/066d2b1e9ab820703db0837a7255d92d30f0c9f5/picohttpparser.c |
| simdutf-LICENSE-WebKit-vendored.txt | `fc8dbc04e03ad4efc08a647ffe7f995b811a95bc04c0e85a56d5277c6593fa5f` | https://raw.githubusercontent.com/oven-sh/WebKit/5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b/Source/WTF/wtf/simdutf/LICENSE-simdutf.txt |
| tinycc-COPYING.txt | `512d2d21b6b3384ba64781abb0208a1b87740bc31e2df48e2b206ddb7e4d5779` | https://raw.githubusercontent.com/oven-sh/tinycc/12882eee073cfe5c7621bcfadf679e1372d4537b/COPYING |
| tinycc-RELICENSING.txt | `2e3ad0627cd0cfcc9a8c0f104774faa3406917276e0e4668d63dc6147adb9ccc` | https://raw.githubusercontent.com/oven-sh/tinycc/12882eee073cfe5c7621bcfadf679e1372d4537b/RELICENSING |
| uucode-LICENSE.md | `75b52b07e8f6ed6b1700ca6e4bcff93a59258624d4fd1ab7eae4c071c860b69b` | https://raw.githubusercontent.com/oven-sh/bun/0d9b296af33f2b851fcbf4df3e9ec89751734ba4/src/unicode/uucode_lib/LICENSE.md |
| zlib-ng-LICENSE.md | `6c9f0d975b41afaa34d22f55bb8986ce69e5cb7ad327cb2b28820cd425edf5ee` | https://raw.githubusercontent.com/zlib-ng/zlib-ng/12731092979c6d07f42da27da673a9f6c7b13586/LICENSE.md |
| zstd-LICENSE.txt | `7055266497633c9025b777c78eb7235af13922117480ed5c674677adc381c9d8` | https://raw.githubusercontent.com/facebook/zstd/f8745da6ff1ad1e7bab384bd1f9d742439278e99/LICENSE |
