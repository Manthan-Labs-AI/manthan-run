/**
 * Manthan Mac catalog (llama.cpp GGUF only). Lane A owns this data.
 *
 * - Every build is pinned to an upstream commit (never "main"); size and sha256
 *   are the upstream LFS metadata read 2026-11-26/27 (no weights downloaded).
 * - Tier plans are ESTIMATES from `shared/mac-memory-model.ts`
 *   (docs/mac-catalog/research-apple-silicon-memory-2026-11-26.md), computed at load.
 * - `validation` never claims a Mac run that is not recorded (see `evidence`).
 * - Hidden entries keep their agent presets so existing deployments still start.
 * Decisions: docs/mac-catalog/curation-decision-2026-11-26.md.
 */
import {
  MAC_MEMORY_TIERS_GB,
  type MacCatalogEntry,
  type MacGgufBuild,
  type MacMemoryTierGb,
  type MacRunRecord,
  type MacTierPlan,
} from "./mac-catalog-types";
import {
  MAC_TIER_CHIPS,
  MAC_TIER_REFERENCE_CHIP,
  estimateDecodeTokS,
  estimateMacFit,
  kvBytesPerTokenQ8,
  SPEED_ERROR,
  type MacArchFacts,
  type MacFit,
} from "./mac-memory-model";

/* GENERATED from Hugging Face API metadata read 2026-11-26/27 (revision sha, LFS sha256, size). */
export const MAC_BUILDS: Record<string, MacGgufBuild[]> = {
  "qwen3.5-2b": [
    {
      quant: "Q4_K_M",
      hfRepo: "bartowski/Qwen_Qwen3.5-2B-GGUF",
      revision: "7d26695454df6de5fbcce2e58681e62dae06ce43",
      file: "Qwen_Qwen3.5-2B-Q4_K_M.gguf",
      sizeBytes: 1396198496,
      sha256: "57a1085840f497d764a7fc5d346922dbde961efb54cc792ea81d694fd846a1d8",
      presetIds: ["qwen3.5-2b"],
      validation: "measured_on_mac",
    },
  ],
  "qwen3.5-4b": [
    {
      quant: "Q4_K_M",
      hfRepo: "jc-builds/Qwen3.5-4B-Q4_K_M-GGUF",
      revision: "816bbda2c1aa35e679d6146eccda1302f460473a",
      file: "Qwen3.5-4B-Q4_K_M.gguf",
      sizeBytes: 2740937888,
      sha256: "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
      presetIds: ["qwen3.5-4b", "qwen3.5-4b-sidecar"],
      validation: "measured_on_mac",
    },
  ],
  "qwen3.5-9b": [
    {
      quant: "Q4_K_M",
      hfRepo: "unsloth/Qwen3.5-9B-GGUF",
      revision: "3885219b6810b007914f3a7950a8d1b469d598a5",
      file: "Qwen3.5-9B-Q4_K_M.gguf",
      sizeBytes: 5680522464,
      sha256: "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
      presetIds: ["qwen3.5-9b"],
      validation: "measured_on_mac",
    },
  ],
  "gemma-4-e4b": [
    {
      quant: "QAT Q4_0",
      hfRepo: "google/gemma-4-E4B-it-qat-q4_0-gguf",
      revision: "4b4a2c1d584be7264f87aac328a1bc739ce81b6c",
      file: "gemma-4-E4B_q4_0-it.gguf",
      sizeBytes: 5154941280,
      sha256: "676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee",
      presetIds: ["gemma-4-e4b"],
      validation: "static_checked",
    },
  ],
  "gemma-4-12b": [
    {
      quant: "QAT Q4_0",
      hfRepo: "google/gemma-4-12B-it-qat-q4_0-gguf",
      revision: "29d097773436b69ff9feafd636ab4cf873786537",
      file: "gemma-4-12b-it-qat-q4_0.gguf",
      sizeBytes: 6975879296,
      sha256: "93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b",
      presetIds: ["gemma-4-12b"],
      validation: "static_checked",
    },
  ],
  "gpt-oss-20b": [
    {
      quant: "MXFP4",
      hfRepo: "ggml-org/gpt-oss-20b-GGUF",
      revision: "41e8a94d15d62070b36cf4553a0250717ecf46b8",
      file: "gpt-oss-20b-MXFP4.gguf",
      sizeBytes: 12109566624,
      sha256: "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
      presetIds: ["gpt-oss-20b"],
      validation: "measured_on_mac",
    },
  ],
  "mellum2.1-12b-thinking": [
    {
      quant: "Q4_K_M",
      hfRepo: "JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF",
      revision: "42f68c5f53975b7b88bd6dca61161ae88dc3c149",
      file: "Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf",
      sizeBytes: 8071295264,
      sha256: "ecc4d5b8107fc219e23c494b2d107552137637b6c6002ee713e0ba8af7fa2755",
      presetIds: ["mellum2.1-12b-thinking", "mellum2.1-thinking"],
      validation: "static_checked",
    },
  ],
  "mellum2-12b-thinking": [
    {
      quant: "Q4_K_M",
      hfRepo: "JetBrains/Mellum2-12B-A2.5B-Thinking-GGUF-Q4_K_M",
      revision: "71a489e7b95efacf89feaaa6fe3b2995f3542409",
      file: "Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf",
      sizeBytes: 8071295040,
      sha256: "489cf0d7ca86ef4683e34e2efe8a46a9b52573bfe994a6ad9c86bf57c7173ccb",
      presetIds: ["mellum2-12b-thinking", "mellum2-12b-a2.5b-thinking", "mellum2-thinking"],
      validation: "measured_on_mac",
    },
  ],
  "north-mini-code-1.0": [
    {
      quant: "UD-IQ3_S",
      hfRepo: "unsloth/North-Mini-Code-1.0-GGUF",
      revision: "e306bb4bf0df610f5471d97a01de2b6e0b24d356",
      file: "North-Mini-Code-1.0-UD-IQ3_S.gguf",
      sizeBytes: 12765339744,
      sha256: "4d0f6bde22b5c784d01f3f160d4a99d763fd44f56ba5deddb1108d58302672c3",
      presetIds: ["north-mini-code-1.0-iq3", "north-mini-code-iq3"],
      validation: "measured_on_mac",
    },
    {
      quant: "Q4_K_M",
      hfRepo: "bartowski/North-Mini-Code-1.0-GGUF",
      revision: "6ff6563002170723a6f7a672bf4c99775be6c0dd",
      file: "North-Mini-Code-1.0-Q4_K_M.gguf",
      sizeBytes: 18744024640,
      sha256: "38a7f05a0bf703be5a9c474d205229d68ffa6c15f8e793923cd2d46c9b77a723",
      presetIds: ["north-mini-code-1.0", "north-mini-code"],
      validation: "measured_on_mac",
    },
  ],
  "qwen3-coder-30b-a3b": [
    {
      quant: "UD-IQ3_XXS",
      hfRepo: "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
      revision: "b17cb02dd882d5b6ab62fc777ad2995f19668350",
      file: "Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf",
      sizeBytes: 12848766112,
      sha256: "d6b85d2b6633c55be3751848acc74fab40d28d93b27dabacd96ceabe10962057",
      presetIds: ["qwen3-coder-30b-a3b-iq3", "qwen3-coder-30b-iq3"],
      validation: "measured_on_mac",
    },
    {
      quant: "Q4_K_M",
      hfRepo: "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
      revision: "b17cb02dd882d5b6ab62fc777ad2995f19668350",
      file: "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
      sizeBytes: 18556689568,
      sha256: "fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad",
      presetIds: ["qwen3-coder-30b-a3b", "qwen3-coder-30b", "qwen3-coder-30b-a3b-instruct"],
      validation: "measured_on_mac",
    },
  ],
  "qwen3.6-35b-a3b": [
    {
      quant: "UD-IQ3_XXS",
      hfRepo: "unsloth/Qwen3.6-35B-A3B-GGUF",
      revision: "a483e9e6cbd595906af30beda3187c2663a1118c",
      file: "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf",
      sizeBytes: 13211155424,
      sha256: "9c964e657212fea1f24905dd7b0a89b82fd807d19fab0b41da14251b07b88fbe",
      presetIds: ["qwen3.6-35b-a3b-iq3"],
      validation: "static_checked",
    },
    {
      quant: "UD-Q3_K_M",
      hfRepo: "unsloth/Qwen3.6-35B-A3B-GGUF",
      revision: "a483e9e6cbd595906af30beda3187c2663a1118c",
      file: "Qwen3.6-35B-A3B-UD-Q3_K_M.gguf",
      sizeBytes: 16600710112,
      sha256: "1b715841683f960bd9a49f008181bd910ee169b78d4cf465b6fde7f4d929ff99",
      presetIds: ["qwen3.6-35b-a3b-q3"],
      validation: "static_checked",
    },
    {
      quant: "UD-IQ4_XS",
      hfRepo: "unsloth/Qwen3.6-35B-A3B-GGUF",
      revision: "a483e9e6cbd595906af30beda3187c2663a1118c",
      file: "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
      sizeBytes: 17730509792,
      sha256: "649d7508507b84638732c4f52c24c8b15843c6dca2f3ff793ae07c14a67ebbb3",
      presetIds: ["qwen3.6-35b-a3b-iq4"],
      validation: "static_checked",
    },
    {
      quant: "Q4_K_M",
      hfRepo: "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF",
      revision: "5c2410d71524f4f72b023ce8daf7a80528226d5f",
      file: "Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf",
      sizeBytes: 22285080192,
      sha256: "b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772",
      presetIds: ["qwen3.6-35b-a3b", "qwen3.6"],
      validation: "static_checked",
    },
    {
      quant: "UD-Q5_K_M",
      hfRepo: "unsloth/Qwen3.6-35B-A3B-GGUF",
      revision: "a483e9e6cbd595906af30beda3187c2663a1118c",
      file: "Qwen3.6-35B-A3B-UD-Q5_K_M.gguf",
      sizeBytes: 26456194016,
      sha256: "c13ce26253ea334df472bd8fbd2d6da66d8a41195c17f6fcbf44c4d20ece0932",
      presetIds: ["qwen3.6-35b-a3b-q5"],
      validation: "static_checked",
    },
    {
      quant: "UD-Q6_K",
      hfRepo: "unsloth/Qwen3.6-35B-A3B-GGUF",
      revision: "a483e9e6cbd595906af30beda3187c2663a1118c",
      file: "Qwen3.6-35B-A3B-UD-Q6_K.gguf",
      sizeBytes: 29308320736,
      sha256: "4fe53b148b46f9b88830e2a3055c5b15c3a4d1e3ddc9a1384a108d8b9d59f043",
      presetIds: ["qwen3.6-35b-a3b-q6"],
      validation: "static_checked",
    },
    {
      quant: "Q8_0",
      hfRepo: "unsloth/Qwen3.6-35B-A3B-GGUF",
      revision: "a483e9e6cbd595906af30beda3187c2663a1118c",
      file: "Qwen3.6-35B-A3B-Q8_0.gguf",
      sizeBytes: 36903140320,
      sha256: "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
      presetIds: ["qwen3.6-35b-a3b-q8"],
      validation: "static_checked",
    },
  ],
  "qwen3.8-27b": [
    {
      quant: "Q4_K_M",
      hfRepo: "bartowski/Qwen3.8-27B-GGUF",
      revision: "87410e7b9a5c21e6ca70c0c9cc5237de909fe621",
      file: "Qwen3.8-27B-Q4_K_M.gguf",
      sizeBytes: 17442399968,
      sha256: "880a52af8317974f7b4b064a6bc29ff49e188b91aa218e08eea3078b6b1cc673",
      presetIds: ["qwen3.8-27b"],
      validation: "static_checked",
    },
  ],
  "gemma-4-26b-a4b": [
    {
      quant: "QAT Q4_0",
      hfRepo: "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
      revision: "d1c082be9cf3c8a514acf63b8761f4b41935842e",
      file: "gemma-4-26B_q4_0-it.gguf",
      sizeBytes: 14439363584,
      sha256: "3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d",
      presetIds: ["gemma-4-26b-a4b", "gemma-4-26b", "gemma4-26b-a4b", "gemma-4"],
      validation: "measured_on_mac",
    },
  ],
  "gemma-4-31b": [
    {
      quant: "QAT Q4_0",
      hfRepo: "google/gemma-4-31B-it-qat-q4_0-gguf",
      revision: "59dde24573e7e61570dba08b18a2e1fe246955ed",
      file: "gemma-4-31B_q4_0-it.gguf",
      sizeBytes: 17651001568,
      sha256: "179cfb99212709597eae5929112cfca677e1bbf566178b479ae1da0c4772874b",
      presetIds: ["gemma-4-31b"],
      validation: "static_checked",
    },
  ],
  "glm-4.7-flash": [
    {
      quant: "UD-IQ3_XXS",
      hfRepo: "unsloth/GLM-4.7-Flash-GGUF",
      revision: "0d32489ecb9db6d2a4fc93bd27ef01519f95474d",
      file: "GLM-4.7-Flash-UD-IQ3_XXS.gguf",
      sizeBytes: 12907368800,
      sha256: "36b022b9cc24dd09bac703def9b065267e7ea3e51367d927958baa21484d745c",
      presetIds: ["glm-4.7-flash-iq3", "glm-4.7-iq3"],
      validation: "measured_on_mac",
    },
    {
      quant: "Q4_K_M",
      hfRepo: "unsloth/GLM-4.7-Flash-GGUF",
      revision: "0d32489ecb9db6d2a4fc93bd27ef01519f95474d",
      file: "GLM-4.7-Flash-Q4_K_M.gguf",
      sizeBytes: 18312339808,
      sha256: "29837ed2c0fc5f51981adf8ac8083fcf80743c598381f13e9f06cbad0498b174",
      presetIds: ["glm-4.7-flash", "glm-4.7", "glm4.7-flash"],
      validation: "static_checked",
    },
  ],
  "ministral-3-14b": [
    {
      quant: "Q4_K_M",
      hfRepo: "mistralai/Ministral-3-14B-Instruct-2512-GGUF",
      revision: "74fac473c43357d7fb2671713608183cc72496d0",
      file: "Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
      sizeBytes: 8239593024,
      sha256: "824e0f3373e69b84f2cae46fdcb9bd1ebc6ab3bfc7acc125d818b7b8178cc613",
      presetIds: ["ministral-3-14b", "ministral-3-14b-instruct", "ministral-3-14b-instruct-2512", "ministral3-14b"],
      validation: "measured_on_mac",
    },
  ],
  "nemotron-cascade-2": [
    {
      quant: "Q4_K_S",
      hfRepo: "bartowski/nvidia_Nemotron-Cascade-2-30B-A3B-GGUF",
      revision: "931b595fc71b7ca14fb9d935af011f69f7c0434c",
      file: "nvidia_Nemotron-Cascade-2-30B-A3B-Q4_K_S.gguf",
      sizeBytes: 22447521216,
      sha256: "25c5e6c11bcd57ca355252c85a40efd3b87a800c649c973f1df2d91aa3e29d8b",
      presetIds: ["nemotron-cascade-2", "nemotron-cascade-2-30b-a3b", "cascade-2"],
      validation: "measured_on_mac",
    },
  ],
  "laguna-xs-2.1": [
    {
      quant: "Q4_K_M",
      hfRepo: "poolside/Laguna-XS-2.1-GGUF",
      revision: "1a37c0a5fb8c7a18e6106decb6be6327d1b63fa6",
      file: "Laguna-XS-2.1-Q4_K_M.gguf",
      sizeBytes: 20274300032,
      sha256: "1ac7079101fca5a6df8c5a7523a3c30ea7d1c0e4b1258090e7d6d4039287f6cb",
      presetIds: ["laguna-xs-2.1", "laguna-xs", "laguna-xs-2", "laguna-xs.2"],
      validation: "measured_on_mac",
    },
  ],
  "qwen3-coder-next": [
    {
      quant: "UD-Q3_K_XL",
      hfRepo: "unsloth/Qwen3-Coder-Next-GGUF",
      revision: "ce09c67b53bc8739eef83fe67b2f5d293c270632",
      file: "Qwen3-Coder-Next-UD-Q3_K_XL.gguf",
      sizeBytes: 36282685440,
      sha256: "91b928f28a2f4b76a0d9147f148311bfe8716ac8e495acc33eb7aace0ad76135",
      presetIds: ["qwen3-coder-next", "qwen3-coder-next-fp8", "qwen3.coder-next"],
      validation: "static_checked",
    },
  ],
  "qwen3.5-27b": [
    {
      quant: "Q4_K_M",
      hfRepo: "bartowski/Qwen_Qwen3.5-27B-GGUF",
      revision: "d7b113c40283f4d99f4eb0ec20d126ad653cc736",
      file: "Qwen_Qwen3.5-27B-Q4_K_M.gguf",
      sizeBytes: 17984872928,
      sha256: "81657841d62f1821c748d0fea6c260b7d3508844fe4e9250253ef81c4e4d9edf",
      presetIds: ["qwen3.5-27b", "qwen3.5"],
      validation: "not_tested_on_mac",
    },
  ],
  "qwen3.6-27b": [
    {
      quant: "Q4_K_M",
      hfRepo: "bartowski/Qwen_Qwen3.6-27B-GGUF",
      revision: "4612927928b49982f8319dc3e2e6f62b9b73b192",
      file: "Qwen_Qwen3.6-27B-Q4_K_M.gguf",
      sizeBytes: 17984872960,
      sha256: "8739a0cbb80036e5dbdced2085f142b8ba86e3235db8b8039b3769fe5fc70843",
      presetIds: ["qwen3.6-27b"],
      validation: "not_tested_on_mac",
    },
  ],
  "qwen3-14b": [
    {
      quant: "Q4_K_M",
      hfRepo: "Qwen/Qwen3-14B-GGUF",
      revision: "530227a7d994db8eca5ab5ced2fb692b614357fd",
      file: "Qwen3-14B-Q4_K_M.gguf",
      sizeBytes: 9001752960,
      sha256: "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0",
      presetIds: ["qwen3-14b", "qwen3.14b", "qwen-3-14b"],
      validation: "not_tested_on_mac",
    },
  ],
  "llama3.1-8b": [
    {
      quant: "Q4_K_M",
      hfRepo: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
      revision: "bf5b95e96dac0462e2a09145ec66cae9a3f12067",
      file: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
      sizeBytes: 4920739232,
      sha256: "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c",
      presetIds: ["llama3.1-8b"],
      validation: "measured_on_mac",
    },
  ],
  "qwen1.5b": [
    {
      quant: "Q4_K_M",
      hfRepo: "bartowski/Qwen2.5-1.5B-Instruct-GGUF",
      revision: "9eadc66189c7641e1ddd226b8267a9119b2ce2d4",
      file: "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
      sizeBytes: 986048768,
      sha256: "1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370",
      presetIds: ["qwen1.5b"],
      validation: "not_tested_on_mac",
    },
  ],
  "deepseek-coder-v2-lite": [
    {
      quant: "Q4_K_M",
      hfRepo: "vwdvaan/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M-GGUF",
      revision: "022038991e2d30832f1a48963f827b0c45e74b73",
      file: "deepseek-coder-v2-lite-instruct-q4_k_m.gguf",
      sizeBytes: 10367958240,
      sha256: "78cbf943a38615eebad61b99b9a7a568ce4f06e1489cc91dd18dbbfa19dd3bc9",
      presetIds: ["deepseek-coder-v2-lite", "deepseek-coder-v2-lite-instruct"],
      validation: "not_tested_on_mac",
    },
  ],
  "iquest-coder-v1-14b-thinking": [
    {
      quant: "Q4_K_M",
      hfRepo: "xhxlb/IQuest-Coder-V1-14B-Thinking-GGUF",
      revision: "5b6442069c2407b00048393fb6f20e13f7a479f1",
      file: "IQuest-Coder-V1-14B-Thinking-Q4_K_M.gguf",
      sizeBytes: 8756047808,
      sha256: "bc710eeb9006496561ebba09f83b12965010c90303abc4d7a7ba0a50337a4be0",
      presetIds: ["iquest-coder-v1-14b-thinking", "iquest-coder-v1-14b", "iquest-14b-thinking"],
      validation: "not_tested_on_mac",
    },
  ],
  "bonsai-2": [
    {
      quant: "PTQ1_0",
      hfRepo: "prism-ml/Ternary-Bonsai-2-27B-gguf",
      revision: "839bd57023c1558945afea70a74fa83c054f35f9",
      file: "Ternary-Bonsai-2-27B-PTQ1_0.gguf",
      sizeBytes: 5946648928,
      sha256: "53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3",
      presetIds: ["bonsai-2", "bonsai-2-27b", "ternary-bonsai-2"],
      validation: "not_tested_on_mac",
    },
  ],
  "qwen3-omni-30b-a3b": [
    {
      quant: "Q4_K_M",
      hfRepo: "ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF",
      revision: "6e35a28f4a19b18730f8949b0c579c6429649ab8",
      file: "Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf",
      sizeBytes: 18557053952,
      sha256: "d9e2876556e7873e02c0359f832432ee2d67ab7dd0cee3efe0f77fd7a1f4dd85",
      presetIds: ["qwen3-omni-30b-a3b", "qwen3-omni", "qwen3-omni-30b-a3b-instruct"],
      validation: "not_tested_on_mac",
    },
  ],
  "devstral-small-2": [
    {
      quant: "Q4_K_M",
      hfRepo: "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF",
      revision: "6e458b8add42681bfd023de5eab93637694aaf82",
      file: "Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf",
      sizeBytes: 14334446752,
      sha256: "d14ba9edee1bb4c4996a726deb81e49ae81800a3216f0774634238c380aee496",
      presetIds: ["devstral-small-2", "devstral-small-2-24b", "devstral-small-2-2512", "devstral-small-24b"],
      validation: "not_tested_on_mac",
    },
  ],
  // Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, Apache-2.0). Size and sha256 from the
  // upstream LFS metadata at the pinned revision, read 2026-12-03. Needs the llama-latest runtime.
  "inkling-2-mini": [
    {
      quant: "UD-Q4_K_M",
      hfRepo: "unsloth/Inkling-2-Mini-GGUF",
      revision: "8078d149286eec7193795413b9e0643da6d11fa1",
      file: "Inkling-2-Mini-UD-Q4_K_M.gguf",
      sizeBytes: 16610544608,
      sha256: "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae",
      presetIds: ["inkling-2-mini"],
      validation: "measured_on_mac",
    },
  ],
};

// ------------------------------------------------------------ arch helpers

/** SWA layers keep a fixed window (+ one 2048-token batch) at q8_0, decimal GB. */
function swaGb(layers: number, kvHeads: number, headDim: number, window: number): number {
  return Math.round(((layers * 2 * kvHeads * headDim * 1.0625 * (window + 2048)) / 1e9) * 1000) / 1000;
}
const kv = kvBytesPerTokenQ8;
/**
 * Decode derates (ESTIMATES, no Mac measurement): llama.cpp's gated-DeltaNet layers on Metal
 * are not purely bandwidth-bound; with only ~3B active bytes per token (hybrid MoE) that
 * overhead dominates, so the bandwidth formula overstates unmeasured hybrid MoE models
 * (dense hybrids are weight-read bound and keep the plain formula). Qwen3-Next (80B, 512 experts) also routes very widely; its 3B-active bytes alone
 * would predict more speed than the 30B-A3B coders, which no published Metal run shows.
 * Replace with measured_on_mac numbers once recorded.
 */
const HYBRID_DERATE = 0.75;
const HYBRID_WIDE_MOE_DERATE = 0.45;

const PROD = "Certification record (production jobs recorded on Mac) and the Mac catalog audit of 2026-11-26, section 'RETAIN (proven on Mac)'";
const NO_RUN = "No Mac run recorded. Static checks: pinned revision, LFS sha256 and size, llama.cpp architecture present at the shipped commit (7fe450e).";
const CERT_DOC = "Certification record";

/**
 * Successful Manthan production jobs on a Mac, one record per build (quant) the job's preset id
 * downloads. Runtime is llama.cpp: the production record shows no successful MLX text job
 * (CERT_DOC section 2 finding 5). Job rows keep the model id only, so the weights revision
 * (downloads used `main` before pinning), n_ctx and chip were not recorded: null, never guessed.
 */
function prodRuns(quants: string[], opts: { jobs?: number; source?: string } = {}): MacRunRecord[] {
  return quants.map((quant) => ({
    runtime: "llamacpp", kind: "production_jobs", quant, modelRevision: null, ctx: null, hardware: null,
    jobs: opts.jobs ?? null, date: null, source: opts.source ?? `${CERT_DOC} section 2 (Mac WORKING rows) and RETAIN list`,
    note: "Job rows record the model id only: weights revision, context and chip not recorded.",
  }));
}

type EntryInput = Omit<MacCatalogEntry, "builds" | "tiers"> & { memory: MacArchFacts };

// ------------------------------------------------------------ entries

const ENTRIES: EntryInput[] = [
  // ---- lightweight / chat
  {
    id: "qwen3.5-2b", displayName: "Qwen3.5 2B", family: "Qwen3.5", developer: "Alibaba Qwen",
    license: "Apache-2.0", licenseNote: null,
    categories: ["lightweight", "chat", "tool_calling"], primaryCategory: "lightweight",
    lifecycle: "recommended", validation: "measured_on_mac", evidence: PROD, runs: prodRuns(["Q4_K_M"]),
    llamaArch: "qwen35", nativeContext: 262_144, supportsTools: true, supportsReasoning: false,
    summary: "Smallest everyday assistant. Fits any Mac, including 8 GB.",
    limitations: ["Short answers and simple tasks only.", "Not for coding agents."],
    rank: 10, tierUseCase: "chat",
    memory: { kvBytesPerToken: kv(6, 2, 256), fixedStateGb: 0.05, activeParamsB: 1.9, hybridLinear: true },
  },
  {
    id: "qwen3.5-4b", displayName: "Qwen3.5 4B", family: "Qwen3.5", developer: "Alibaba Qwen",
    license: "Apache-2.0", licenseNote: null,
    categories: ["lightweight", "chat", "tool_calling"], primaryCategory: "lightweight",
    lifecycle: "recommended", validation: "measured_on_mac", evidence: PROD, runs: prodRuns(["Q4_K_M"]),
    llamaArch: "qwen35", nativeContext: 262_144, supportsTools: true, supportsReasoning: false,
    summary: "Fast small assistant for chat, summaries and simple tool use.",
    limitations: ["Weak on multi-step coding."],
    rank: 11, tierUseCase: "chat",
    memory: { kvBytesPerToken: kv(8, 4, 256), fixedStateGb: 0.08, activeParamsB: 4, hybridLinear: true },
  },
  {
    id: "qwen3.5-9b", displayName: "Qwen3.5 9B", family: "Qwen3.5", developer: "Alibaba Qwen",
    license: "Apache-2.0", licenseNote: null,
    categories: ["chat", "tool_calling", "structured_output"], primaryCategory: "chat",
    lifecycle: "recommended", validation: "measured_on_mac",
    evidence: "Recorded run on a 32 GB M1 Pro Mac, 2026-12-10, release-candidate build (unified 0.1.0): pull picked Q4_K_M; core 23 pass / 0 fail / 3 skip, extended 14 / 0, offline restart, Claude Code (2 turns, prompt cache reused) and OpenCode (2 turns) pass.",
    runs: [
      {
        runtime: "llamacpp", kind: "benchmark", quant: "Q4_K_M", modelRevision: "3885219b6810b007914f3a7950a8d1b469d598a5", ctx: 40_960, decodeTokS: 21.0,
        hardware: "M1 Pro, 32 GB", date: "2026-12-10",
        source: "Recorded run on a 32 GB M1 Pro Mac, 2026-12-10, release-candidate build: speed comparison against upstream llama.cpp and Ollama (same GGUF)",
        note: "Engine v1.1.0-manthan1, controlled settings (f16 KV, 1 request at a time); median of 7 workloads, 1 repetition; prefill 138-197 tok/s. The same GGUF on unmodified upstream llama.cpp and on Ollama decoded at about 21.4 tok/s (parity within 2%).",
      },
    ],
    llamaArch: "qwen35", nativeContext: 262_144, supportsTools: true, supportsReasoning: false,
    summary: "Our recommended general assistant from 18 GB up; usable on 16 GB at modest speed.",
    limitations: ["Coding agents work better on 30B-class models."],
    rank: 12, tierUseCase: "chat",
    memory: { kvBytesPerToken: kv(8, 4, 256), fixedStateGb: 0.1, activeParamsB: 9, hybridLinear: true },
  },
  {
    id: "gemma-4-e4b", displayName: "Gemma 4 E4B", family: "Gemma 4", developer: "Google",
    license: "Apache-2.0", licenseNote: null,
    categories: ["lightweight", "chat", "structured_output"], primaryCategory: "lightweight",
    lifecycle: "available", validation: "static_checked", evidence: NO_RUN,
    llamaArch: "gemma4", nativeContext: 131_072, supportsTools: true, supportsReasoning: true,
    summary: "Small Google model with good writing quality for 16 GB Macs.",
    limitations: ["Not tested on a Mac yet.", "Tool use less reliable than Qwen3.5 at this size."],
    rank: 20, tierUseCase: "chat",
    memory: { kvBytesPerToken: kv(7, 2, 512), fixedStateGb: swaGb(17, 2, 256, 512), activeParamsB: 4.5 },
  },
  {
    id: "gemma-4-12b", displayName: "Gemma 4 12B", family: "Gemma 4", developer: "Google",
    license: "Apache-2.0", licenseNote: null,
    categories: ["chat", "structured_output", "long_context"], primaryCategory: "chat",
    lifecycle: "available", validation: "static_checked", evidence: NO_RUN,
    llamaArch: "gemma4", nativeContext: 262_144, supportsTools: true, supportsReasoning: true,
    summary: "Mid-size Google model for writing, extraction and structured output.",
    limitations: ["Not tested on a Mac yet.", "Not a coding-agent pick."],
    rank: 21, tierUseCase: "chat",
    memory: { kvBytesPerToken: kv(8, 1, 512), fixedStateGb: swaGb(40, 8, 256, 1024), activeParamsB: 12 },
  },
  {
    id: "gpt-oss-20b", displayName: "gpt-oss 20B", family: "gpt-oss", developer: "OpenAI",
    license: "Apache-2.0", licenseNote: "Apache 2.0 plus the OpenAI gpt-oss usage policy.",
    categories: ["reasoning", "tool_calling", "chat"], primaryCategory: "reasoning",
    lifecycle: "recommended", validation: "measured_on_mac",
    evidence: "Recorded runs on a 32 GB M1 Pro Mac, 2026-12-08 and 2026-12-09, 0.1.0 release candidates: core 24 pass / 1 fail (the model refuses one privacy prompt), Claude Code (2 turns, prompt cache reused), OpenCode (2 turns) and offline pass. On the 2026-12-10 candidate the second Claude Code turn did not run: other apps left too little free memory.",
    runs: [
      {
        runtime: "llamacpp", kind: "benchmark", quant: "MXFP4", modelRevision: null, ctx: 40_960, decodeTokS: 41.8,
        hardware: "M1 Pro, 32 GB", date: "2026-12-08",
        source: "Recorded run on a 32 GB M1 Pro Mac, 2026-12-08, release-candidate build: speed comparison against upstream llama.cpp and Ollama (same GGUF)",
        note: "Release-candidate build, f16 KV, 1 request at a time, short prompts, 1-2 rounds: preliminary. Weights revision not recorded.",
      },
    ],
    llamaArch: "gpt-oss", nativeContext: 131_072, supportsTools: true, supportsReasoning: true,
    summary: "Fast reasoning model with adjustable thinking effort; needs 24 GB or more.",
    limitations: ["Narrow world knowledge for its size."],
    rank: 13, tierUseCase: "chat",
    memory: { kvBytesPerToken: kv(12, 8, 64), fixedStateGb: swaGb(12, 8, 64, 128), activeParamsB: 3.6, totalParamsB: 20.9 },
  },
  // ---- coding
  {
    id: "qwen3.6-35b-a3b", displayName: "Qwen3.6 35B-A3B", family: "Qwen3.6", developer: "Alibaba Qwen",
    license: "Apache-2.0", licenseNote: null,
    categories: ["coding", "tool_calling", "chat", "long_context"], primaryCategory: "coding",
    lifecycle: "recommended", validation: "static_checked",
    evidence: `${NO_RUN} Strong coding candidate. The coding default stays Qwen3 Coder 30B-A3B until a llama.cpp Mac run of this model is recorded; tier verdicts cap at minimum until then (linear-attention hybrid rule). The only speed on record is a third-party MLX number (see runs), not a llama.cpp measurement.`,
    runs: [{
      runtime: "mlx", kind: "published_third_party", quant: "MLX 4-bit", modelRevision: null, ctx: 1024,
      hardware: "M4 Pro, 48 GB", decodeTokS: 79, date: null,
      source: "docs/mac-catalog/research-general-reasoning-light-2026-11-26.md (Qwen3.6-35B-A3B; oMLX community benchmark)",
      note: "MLX, not llama.cpp; 79-86 tok/s at 1K context. Historical context only; never shown as a Manthan or llama.cpp measurement.",
    }],
    llamaArch: "qwen35moe", nativeContext: 262_144, supportsTools: true, supportsReasoning: false,
    summary: "Strong coding candidate with long context; becomes the coding default once tested on a Mac.",
    limitations: ["Not tested on a Mac yet; speed is an estimate.", "Needs 24 GB or more."],
    rank: 2, tierUseCase: "coding",
    memory: { kvBytesPerToken: kv(10, 2, 256), fixedStateGb: 0.06, activeParamsB: 3, totalParamsB: 35, hybridLinear: true, decodeDerate: HYBRID_DERATE },
  },
  {
    id: "qwen3-coder-30b-a3b", displayName: "Qwen3 Coder 30B-A3B", family: "Qwen3 Coder", developer: "Alibaba Qwen",
    license: "Apache-2.0", licenseNote: null,
    categories: ["coding", "tool_calling"], primaryCategory: "coding",
    lifecycle: "recommended", validation: "measured_on_mac",
    evidence: `${PROD}. Default coding pick on 24 GB and up until Qwen3.6 35B-A3B records a Mac run.`,
    runs: prodRuns(["UD-IQ3_XXS", "Q4_K_M"]),
    llamaArch: "qwen3moe", nativeContext: 262_144, supportsTools: true, supportsReasoning: false,
    summary: "Default coding model: proven coding agent on Mac, fast for its size.",
    limitations: ["Older than Qwen3.6; slightly weaker on hard tasks."],
    rank: 1, tierUseCase: "coding",
    memory: { kvBytesPerToken: kv(48, 4, 128), activeParamsB: 3.3, totalParamsB: 30.5 },
  },
  {
    id: "north-mini-code-1.0", displayName: "North Mini Code 1.0", family: "North", developer: "Cohere",
    license: "Apache-2.0", licenseNote: null,
    categories: ["coding", "tool_calling"], primaryCategory: "coding",
    lifecycle: "recommended", validation: "measured_on_mac", evidence: PROD, runs: prodRuns(["UD-IQ3_S", "Q4_K_M"]),
    llamaArch: "cohere2moe", nativeContext: 131_072, supportsTools: true, supportsReasoning: false,
    summary: "Compact coding model with small memory for long context.",
    limitations: ["Smaller community than Qwen; fewer client templates tested."],
    rank: 3, tierUseCase: "coding",
    memory: { kvBytesPerToken: kv(13, 4, 128), fixedStateGb: swaGb(36, 4, 128, 4096), activeParamsB: 3, totalParamsB: 30 },
  },
  {
    id: "mellum2.1-12b-thinking", displayName: "Mellum 2.1 12B Thinking", family: "Mellum", developer: "JetBrains",
    license: "Apache-2.0", licenseNote: null,
    categories: ["coding", "reasoning", "tool_calling"], primaryCategory: "coding",
    lifecycle: "recommended", validation: "static_checked", evidence: NO_RUN,
    llamaArch: "mellum", nativeContext: 131_072, supportsTools: true, supportsReasoning: true,
    summary: "Small coding model that thinks before it edits; the coding pick for Macs too small for 30B-class models.",
    limitations: ["Not tested on a Mac yet.", "Always thinks, so first tokens arrive later."],
    rank: 4, tierUseCase: "coding",
    memory: { kvBytesPerToken: kv(28, 4, 128), activeParamsB: 2.5, totalParamsB: 12 },
  },
  {
    id: "qwen3.8-27b", displayName: "Qwen3.8 27B", family: "Qwen3.8", developer: "Alibaba Qwen",
    license: "Apache-2.0", licenseNote: null,
    categories: ["coding", "chat", "tool_calling", "long_context"], primaryCategory: "coding",
    lifecycle: "available", validation: "not_tested_on_mac",
    evidence: "5 failed jobs on 20 Oct, 3 were the MLX runtime ('No user query found in messages'), an environment failure, not the model. No passing llama.cpp Mac run recorded.",
    llamaArch: "qwen35", nativeContext: 262_144, supportsTools: true, supportsReasoning: false,
    summary: "Dense 27B model: high quality, slower than the 3B-active coding models.",
    limitations: ["Dense: about a third of the speed of Qwen3.6 35B-A3B.", "No passing Mac run recorded."],
    rank: 30, tierUseCase: "coding",
    memory: { kvBytesPerToken: kv(16, 4, 256), fixedStateGb: 0.15, activeParamsB: 27, hybridLinear: true },
  },
  {
    id: "glm-4.7-flash", displayName: "GLM-4.7 Flash", family: "GLM", developer: "Z.ai",
    license: "MIT", licenseNote: null,
    categories: ["coding", "tool_calling", "chat"], primaryCategory: "coding",
    lifecycle: "available", validation: "measured_on_mac",
    evidence: `${PROD} (IQ3_XXS build only; the Q4_K_M build has no recorded run)`, runs: prodRuns(["UD-IQ3_XXS"]),
    llamaArch: "deepseek2", nativeContext: 202_752, supportsTools: true, supportsReasoning: false,
    summary: "Capable coding and chat model; works best under 64k context.",
    limitations: ["Quality drops past about 64k tokens of context.", "Large KV cache per token."],
    rank: 31, tierUseCase: "coding",
    memory: { kvBytesPerToken: Math.round(0.445e9 / 8192), activeParamsB: 3, totalParamsB: 30 },
  },
  {
    id: "laguna-xs-2.1", displayName: "Laguna XS 2.1", family: "Laguna", developer: "Poolside",
    license: "OpenMDW-1.1", licenseNote: null,
    categories: ["coding", "tool_calling", "reasoning"], primaryCategory: "coding",
    lifecycle: "available", validation: "measured_on_mac", evidence: "Certification record: WORKING on Mac, 620 jobs",
    runs: prodRuns(["Q4_K_M"], { jobs: 620, source: `${CERT_DOC} section 1.2 row 13 (WORKING on Mac, 620 jobs)` }),
    llamaArch: "laguna", nativeContext: 131_072, supportsTools: true, supportsReasoning: true,
    summary: "Agentic coding model from Poolside, proven on Mac.",
    limitations: ["One download size only; needs 32 GB."],
    rank: 32, tierUseCase: "coding",
    memory: { kvBytesPerToken: kv(10, 8, 128), fixedStateGb: swaGb(30, 8, 128, 512), activeParamsB: 3, totalParamsB: 33 },
  },
  {
    id: "qwen3-coder-next", displayName: "Qwen3 Coder Next", family: "Qwen3 Coder", developer: "Alibaba Qwen",
    license: "Apache-2.0", licenseNote: null,
    categories: ["coding", "tool_calling", "long_context"], primaryCategory: "coding",
    lifecycle: "available", validation: "static_checked", evidence: NO_RUN,
    llamaArch: "qwen3next", nativeContext: 262_144, supportsTools: true, supportsReasoning: false,
    summary: "Largest coding model, for 48-64 GB Macs.",
    limitations: ["Needs 48 GB or more; 64 GB for a longer context.", "Not tested on a Mac yet; speed is an estimate."],
    rank: 33, tierUseCase: "coding",
    memory: { kvBytesPerToken: kv(12, 2, 256), fixedStateGb: 0.1, activeParamsB: 3, totalParamsB: 80, hybridLinear: true, decodeDerate: HYBRID_WIDE_MOE_DERATE },
  },
  // ---- chat / reasoning / long context
  {
    id: "gemma-4-26b-a4b", displayName: "Gemma 4 26B-A4B", family: "Gemma 4", developer: "Google",
    license: "Apache-2.0", licenseNote: null,
    categories: ["chat", "structured_output", "long_context", "tool_calling"], primaryCategory: "chat",
    lifecycle: "recommended", validation: "measured_on_mac", evidence: "Certification record: WORKING on Mac, 3,830 jobs",
    runs: prodRuns(["QAT Q4_0"], { jobs: 3830, source: `${CERT_DOC} section 1.2 row 9 (WORKING on Mac, 3,830 jobs)` }),
    llamaArch: "gemma4", nativeContext: 262_144, supportsTools: true, supportsReasoning: true,
    summary: "Our recommended chat and structured-output model for Macs, very small memory for long context.",
    limitations: ["Not recommended as a coding agent."],
    lifecycleReason: "Recommended for chat and structured output, not for coding.",
    rank: 5, tierUseCase: "chat",
    memory: { kvBytesPerToken: kv(5, 2, 512), fixedStateGb: swaGb(25, 8, 256, 1024), activeParamsB: 3.8, totalParamsB: 25.2 },
  },
  {
    id: "gemma-4-31b", displayName: "Gemma 4 31B", family: "Gemma 4", developer: "Google",
    license: "Apache-2.0", licenseNote: null,
    categories: ["long_context", "chat", "structured_output"], primaryCategory: "long_context",
    lifecycle: "available", validation: "static_checked", evidence: NO_RUN,
    llamaArch: "gemma4", nativeContext: 262_144, supportsTools: true, supportsReasoning: true,
    summary: "Dense Google model for long documents on 48-64 GB Macs.",
    limitations: ["Dense 31B: slow decode.", "Not tested on a Mac yet."],
    rank: 34, tierUseCase: "long",
    memory: { kvBytesPerToken: kv(10, 4, 512), fixedStateGb: swaGb(50, 16, 256, 1024), activeParamsB: 30.7 },
  },
  {
    id: "ministral-3-14b", displayName: "Ministral 3 14B", family: "Ministral 3", developer: "Mistral AI",
    license: "Apache-2.0", licenseNote: null,
    categories: ["chat", "tool_calling"], primaryCategory: "chat",
    lifecycle: "available", validation: "measured_on_mac", evidence: `${PROD} (thin evidence)`, runs: prodRuns(["Q4_K_M"]),
    llamaArch: "mistral3", nativeContext: 262_144, supportsTools: true, supportsReasoning: false,
    summary: "Mid-size Mistral assistant with tool use.",
    limitations: ["Large KV cache per token for its size."],
    rank: 35, tierUseCase: "chat",
    memory: { kvBytesPerToken: kv(40, 8, 128), activeParamsB: 13.5 },
  },
  {
    id: "nemotron-cascade-2", displayName: "Nemotron Cascade 2", family: "Nemotron", developer: "NVIDIA",
    license: "NVIDIA Open Model License", licenseNote: "NVIDIA Open Model License (commercial use allowed; attribution and terms apply).",
    categories: ["reasoning", "chat", "long_context"], primaryCategory: "reasoning",
    lifecycle: "available", validation: "measured_on_mac", evidence: PROD, runs: prodRuns(["Q4_K_S"]),
    llamaArch: "nemotron_h_moe", nativeContext: 262_144, supportsTools: true, supportsReasoning: true,
    summary: "Reasoning model with very small memory for long context.",
    limitations: ["Reasoning and math, not a coding-agent pick."],
    lifecycleReason: "Reasoning, not coding.",
    rank: 36, tierUseCase: "chat",
    memory: { kvBytesPerToken: kv(6, 2, 128), fixedStateGb: 0.1, activeParamsB: 3, totalParamsB: 31.6 },
  },
  // ---- hidden (presets kept so existing deployments start)
  ...hidden("mellum2-12b-thinking", "Mellum 2 12B Thinking", "JetBrains", "Apache-2.0", "mellum", 131_072, "Replaced by Mellum 2.1 (same size, newer weights).", { kvBytesPerToken: kv(28, 4, 128), activeParamsB: 2.5, totalParamsB: 12 }, "measured_on_mac", PROD, prodRuns(["Q4_K_M"])),
  ...hidden("qwen3.5-27b", "Qwen3.5 27B", "Alibaba Qwen", "Apache-2.0", "qwen35", 262_144, "Superseded by Qwen3.8 27B; never run on Mac.", { kvBytesPerToken: kv(16, 4, 256), activeParamsB: 27, hybridLinear: true }),
  ...hidden("qwen3.6-27b", "Qwen3.6 27B", "Alibaba Qwen", "Apache-2.0", "qwen35", 262_144, "Superseded by Qwen3.8 27B; never run on Mac.", { kvBytesPerToken: kv(16, 4, 256), activeParamsB: 27, hybridLinear: true }),
  ...hidden("qwen3-14b", "Qwen3 14B", "Alibaba Qwen", "Apache-2.0", "qwen3", 40_960, "Older generation; Qwen3.5 9B is better and smaller; 40k native context.", { kvBytesPerToken: kv(40, 8, 128), activeParamsB: 14.8 }),
  ...hidden("llama3.1-8b", "Llama 3.1 8B", "Meta", "Llama 3.1 Community License", "llama", 131_072, "Old generation; weak tool use. Kept for research benchmarks.", { kvBytesPerToken: kv(32, 8, 128), activeParamsB: 8 }, "measured_on_mac", "Recorded decode benchmarks on a 32 GB M1 Pro Mac, 2026-10-26", [
    {
      runtime: "llamacpp", kind: "benchmark", quant: "Q4_K_M", modelRevision: null, ctx: 4096,
      hardware: "M1 Pro 14-core GPU, 32 GB (MacBookPro18,3)", decodeTokS: 21.11, date: "2026-10-26",
      source: "Recorded run on a 32 GB M1 Pro Mac, 2026-10-26: short API run through the local server",
      note: "llama-server b11146-slotckpt1 (7fe450e), -ngl 99, flash attention, KV q8_0, parallel 1. Local file Llama-3.1-8B-Instruct-Q4_K_M.gguf; weights revision not logged.",
    },
    {
      runtime: "mlx", kind: "published_third_party", quant: "MLX 4-bit", modelRevision: null, ctx: 1024,
      hardware: "M1 Pro 14-core GPU, 16 GB", decodeTokS: 37.1, date: null,
      source: "Published third-party oMLX benchmark (j2reckh3), cited 2026-10-26",
      note: "MLX, published by a third party. Not our run and not a llama.cpp measurement.",
    },
  ]),
  ...hidden("qwen1.5b", "Qwen2.5 1.5B", "Alibaba Qwen", "Apache-2.0", "qwen2", 32_768, "Replaced by Qwen3.5 2B.", { kvBytesPerToken: kv(28, 2, 128), activeParamsB: 1.5 }),
  ...hidden("deepseek-coder-v2-lite", "DeepSeek Coder V2 Lite", "DeepSeek", "DeepSeek License", "deepseek2", 131_072, "Old generation coding model; license is a custom DeepSeek license.", { kvBytesPerToken: 16_524, activeParamsB: 2.4, totalParamsB: 15.7 }),
  ...hidden("iquest-coder-v1-14b-thinking", "IQuest Coder V1 14B Thinking", "IQuest", "none declared", "qwen2", 131_072, "GGUF repos declare no license (unsafe).", { kvBytesPerToken: kv(48, 8, 128), activeParamsB: 14 }),
  ...hidden("bonsai-2", "Ternary Bonsai 2 27B", "Prism ML", "Apache-2.0", "qwen35", 262_144, "1-bit research build; quality not established.", { kvBytesPerToken: kv(16, 4, 256), activeParamsB: 27, hybridLinear: true }),
  ...hidden("qwen3-omni-30b-a3b", "Qwen3 Omni 30B-A3B", "Alibaba Qwen", "Apache-2.0", "qwen3vlmoe", 32_768, "Omni audio is a platform-only deferred capability.", { kvBytesPerToken: kv(48, 4, 128), activeParamsB: 3, totalParamsB: 30 }),
  ...hidden("devstral-small-2", "Devstral Small 2 24B", "Mistral AI", "Mistral custom", "mistral3", 393_216, "Dense 24B is slow on Mac versus 3B-active coders; custom license; never run on Mac.", { kvBytesPerToken: kv(40, 8, 128), activeParamsB: 24 }),
  // Inkling 2 Mini (public build only: oss/overrides). Offered in the open-source release; run on
  // a 32 GB M1 Pro on 8 Dec 2026 (release-candidate builds). The only model on the llama-latest
  // runtime (upstream v1.1.0); every other entry keeps the default pin.
  // Facts read from the pinned GGUF header (2026-12-03): arch inkling2_loop, 24 physical
  // blocks, loop over blocks 6-17 run `inkling2_loop.loop.count` = 3 times (48 cache slots:
  // 8 full-attention, 40 sliding window 1024), 8 KV heads x 128, context_length 1,048,576.
  // The loop count is read from the GGUF by llama.cpp; Manthan passes no override flag.
  // Ollama comparisons must load this same file (same revision and sha256).
  {
    id: "inkling-2-mini", displayName: "Inkling 2 Mini", family: "Inkling 2", developer: "Thinking Machines",
    license: "Apache-2.0", licenseNote: null,
    categories: ["chat", "reasoning", "tool_calling"], primaryCategory: "chat",
    lifecycle: "available", validation: "measured_on_mac",
    evidence: "Recorded runs on a 32 GB M1 Pro Mac, 2026-12-08, release-candidate builds (see runs). Static checks: pinned revision, LFS sha256 and size, GGUF header (inkling2_loop, loop.count 3), architecture and Metal kernels present in llama.cpp v1.1.0 (1715275, llama-latest).",
    runs: [
      {
        runtime: "llamacpp", kind: "benchmark", quant: "UD-Q4_K_M", modelRevision: "8078d149286eec7193795413b9e0643da6d11fa1", ctx: 32_768,
        hardware: "M1 Pro, 32 GB", date: "2026-12-08",
        source: "Recorded run on a 32 GB M1 Pro Mac, 2026-12-08, release-candidate build: product serve re-test",
        note: "Product serve with --ctx 32768 (2 requests at a time, q8_0 KV): core 25 pass / 0 fail / 1 skip, reasoning probe 8 / 8, extended 13 / 0 / 1, tools and code pass on both APIs, prompt reuse 99.5-99.8%, OpenCode two-turn task outcome pass; Claude Code turn 1 not completed within the harness's 260 s limit (prompt processing about 90 tok/s). The default 65,536 x 1 start reached memory pressure level 2 twice.",
      },
      {
        runtime: "llamacpp", kind: "benchmark", quant: "UD-Q4_K_M", modelRevision: "8078d149286eec7193795413b9e0643da6d11fa1", ctx: 8_192, decodeTokS: 15.2,
        hardware: "M1 Pro, 32 GB", date: "2026-12-08",
        source: "Recorded run on a 32 GB M1 Pro Mac, 2026-12-08, release-candidate build: controlled speed comparison",
        note: "Preliminary: Manthan engine v1.1.0-manthan1 with the controlled settings (f16 KV, 1 request at a time, greedy), median engine-reported decode over 6 short prompts x 2 interleaved rounds.",
      },
    ],
    llamaArch: "inkling2_loop", nativeContext: 1_048_576, supportsTools: true, supportsReasoning: true,
    summary: "Looped-layer assistant with reasoning and tool use.",
    limitations: [
      "Slow prompt processing on a 32 GB M1 Pro (about 90 tokens per second): long coding-agent prompts take minutes.",
      "Needs the newer bundled runtime (llama.cpp v1.1.0).",
      "Prompt reuse uses context checkpoints only (hybrid memory cannot shift the cache).",
    ],
    rank: 905, tierUseCase: "chat",
    // Quality floor: its 16k-token workloads need about 20,480 tokens of context (model-limits).
    minUsableContext: 20_480,
    // LATEST_LLAMA_RUNTIME_ID. A literal, not an import: this module is bundled into the
    // web console, and shared/llama-runtimes.ts uses node globals. A test pins the match.
    llamaRuntime: "llama-latest",
    // Estimates: the looped core re-reads its weights each pass, so active bytes per token
    // exceed one pass; Metal lacks the indexed attention bias and uses the dense mask.
    // Compute (calibrated from a recorded run, 8 Dec 2026): that
    // dense relative-position bias makes the Metal compute buffer grow with ONE slot's context x
    // n_ubatch (engine logs: 427 MiB + 0.291 MiB per token at n_ubatch 1,024). A 2 x 32,768 run
    // measured a 20.06 GiB Metal delta where the generic estimate planned 0.32 GiB of compute;
    // 110,000 bytes per token at the default n_ubatch 512 plus a 0.75 GiB base (0.21 measured +
    // slack) covers it. If Inkling is ever started with another -ub, scale the constant with it.
    memory: { kvBytesPerToken: kv(8, 8, 128), fixedStateGb: swaGb(40, 8, 128, 1024), activeParamsB: 4.2, totalParamsB: 26.4, decodeDerate: HYBRID_DERATE, computeBaseGib: 0.75, computeBytesPerSlotCtxToken: 110_000 },
  },
];

// ------------------------------------------------------------ public build: Gemma 4 KV on Metal
//
// Gemma 4 prefers f16 KV on Metal: q8_0 KV costs it 23% decode at a 33-token prompt and 32% at
// 2.4k tokens in the Metal flash-attention kernel (decode measurements on a 32 GB M1 Pro,
// 8 Dec 2026). The local serve memory
// plan budgets f16 (its sliding-window state doubles too) and uses it only when it keeps the q8_0
// plan's context; the agent starts f16 only for Gemma 4 (`isGemma4Model`, `localPlannedKvType`).
// New lines that patch the entries above, so the monorepo catalog lines stay intact.
for (const e of ENTRIES) {
  if (e.llamaArch === "gemma4") e.memory = { ...e.memory, metalKvType: "f16", fixedStateIsKv: true };
}

// ------------------------------------------------------------ public build: Mac runs of 8 Dec 2026
//
// Recorded runs of the public release-candidate builds on one 32 GB M1 Pro, 8 Dec 2026.
// Facts are copied from the run records; null where they did not record a value. Added as new lines
// that patch the entries above, so this override keeps every line of the monorepo catalog
// (oss/boundary.test.ts); the commercial catalog (shared/mac-catalog.ts) is unchanged.
// Inkling 2 Mini is override-only and carries its runs in its own entry.
// Qwen3.6 35B-A3B (UD-IQ3_XXS, two recorded runs) is NOT applied here, pending a release decision: a
// recorded run proves the qwen35moe arch and lifts rule 10, which makes Qwen3.6 the coding default
// on 24 GB and changes its build on 24-64 GB (32 GB: Q4_K_M to UD-IQ4_XS).
const CAMPAIGN = "Recorded run on a 32 GB M1 Pro Mac, 2026-12-08, release-candidate build";
const CAMPAIGN_MAC = "M1 Pro, 32 GB";

function campaignRun(r: Pick<MacRunRecord, "quant" | "modelRevision" | "ctx" | "source" | "note"> & { decodeTokS?: number }): MacRunRecord {
  return { runtime: "llamacpp", kind: "benchmark", hardware: CAMPAIGN_MAC, date: "2026-12-08", ...r };
}

/** Engine-only rows of the preliminary competitive benchmark (same GGUF on every engine). */
const CAMPAIGN_BENCH_NOTE =
  "Preliminary: Manthan engine with the controlled settings (f16 KV, 1 request at a time, greedy), median engine-reported decode over 6 short prompts x 2 interleaved rounds.";

const CAMPAIGN_RUNS: Record<string, { runs: MacRunRecord[]; evidence: (current: string) => string; limitation?: string; summary?: string }> = {
  "qwen3.5-9b": {
    runs: [
      campaignRun({
        quant: "Q4_K_M", modelRevision: "3885219b6810b007914f3a7950a8d1b469d598a5", ctx: 65_536,
        source: `${CAMPAIGN}: product serve (manthan serve --offline --yes)`,
        note: "Product serve, 2 requests at a time, q8_0 KV: core 23 pass / 0 fail / 3 skip, extended 13 / 0, offline 11 pass, Claude Code and OpenCode two-turn tasks pass, prompt cache and session isolation pass on both APIs. Decode 20.5 tok/s on a short prompt, 16.2-18.4 tok/s at 0.7-3.8k tokens of context.",
      }),
      campaignRun({
        quant: "Q4_K_M", modelRevision: "3885219b6810b007914f3a7950a8d1b469d598a5", ctx: 40_960, decodeTokS: 21.0,
        source: `${CAMPAIGN}: controlled speed comparison`, note: CAMPAIGN_BENCH_NOTE,
      }),
    ],
    evidence: () => `Recorded runs on a 32 GB M1 Pro Mac, 2026-12-08, release-candidate build (see runs).`,
  },
  "gpt-oss-20b": {
    runs: [
      campaignRun({
        quant: "MXFP4", modelRevision: "41e8a94d15d62070b36cf4553a0250717ecf46b8", ctx: 65_536,
        source: `${CAMPAIGN}: product serve (manthan serve --offline --yes)`,
        note: "Product serve, reasoning on: every check passes except OpenAI multi-turn, where the model refuses on policy grounds (model behaviour; the Anthropic surface passes); reasoning kept in its own field on both APIs; Claude Code and OpenCode two-turn tasks pass. Decode 43.3 tok/s (OpenAI stream, 142 tokens); recorded samples 40.2-42.4 tok/s.",
      }),
      campaignRun({
        quant: "MXFP4", modelRevision: "41e8a94d15d62070b36cf4553a0250717ecf46b8", ctx: 40_960, decodeTokS: 41.8,
        source: `${CAMPAIGN}: controlled speed comparison`, note: CAMPAIGN_BENCH_NOTE,
      }),
    ],
    evidence: () => `Recorded runs on a 32 GB M1 Pro Mac, 2026-12-08, release-candidate build (see runs).`,
  },
  "gemma-4-26b-a4b": {
    runs: [
      campaignRun({
        quant: "QAT Q4_0", modelRevision: "d1c082be9cf3c8a514acf63b8761f4b41935842e", ctx: 65_536,
        source: `${CAMPAIGN}: product serve`,
        note: "Product serve, 2 requests at a time, q8_0 KV: core 21 pass (the 2 thinking-separation fails are a harness expectation), extended 14 / 0, offline 9 / 0, prompt cache and session isolation pass on both APIs, Claude Code and OpenCode two-turn tasks pass. Decode 21.6-24.5 tok/s at 2.4-8k tokens of context.",
      }),
      campaignRun({
        quant: "QAT Q4_0", modelRevision: "d1c082be9cf3c8a514acf63b8761f4b41935842e", ctx: 40_960, decodeTokS: 46.6,
        source: `${CAMPAIGN}: controlled speed comparison`, note: CAMPAIGN_BENCH_NOTE,
      }),
    ],
    evidence: (current) => `${current}; recorded runs on a 32 GB M1 Pro Mac, 2026-12-08, release-candidate build (see runs).`,
  },
};

for (const [i, e] of ENTRIES.entries()) {
  const p = CAMPAIGN_RUNS[e.id];
  if (!p) continue;
  const quants = new Set(p.runs.map((r) => r.quant));
  const limitations = e.limitations.flatMap((l) => (/^Not tested on a Mac yet/.test(l) ? (p.limitation ? [p.limitation] : []) : [l]));
  ENTRIES[i] = { ...e, validation: "measured_on_mac", evidence: p.evidence(e.evidence), runs: [...(e.runs ?? []), ...p.runs], limitations, ...(p.summary ? { summary: p.summary } : {}) };
  MAC_BUILDS[e.id] = MAC_BUILDS[e.id]!.map((b) => (quants.has(b.quant) ? { ...b, validation: "measured_on_mac" as const } : b));
}

function hidden(
  id: string, displayName: string, developer: string, license: string, llamaArch: string,
  nativeContext: number, reason: string, memory: MacArchFacts,
  validation: MacCatalogEntry["validation"] = "not_tested_on_mac", evidence = "No Mac run recorded.",
  runs?: MacRunRecord[],
): EntryInput[] {
  return [{
    id, displayName, family: displayName.split(" ")[0]!, developer, license, licenseNote: null,
    categories: ["chat"], primaryCategory: "chat", lifecycle: "hidden", validation, evidence, ...(runs ? { runs } : {}),
    llamaArch, nativeContext, supportsTools: true, supportsReasoning: false,
    summary: displayName, limitations: [reason], lifecycleReason: reason, rank: 900,
    tierUseCase: "chat", memory,
  }];
}

// ------------------------------------------------------------ tier plans

const VERDICT_ORDER: Record<MacFit, number> = { not_suitable: 0, minimum: 1, recommended: 2 };

/** Quant floor (doc rule 9): no 2-bit, nothing below 3-bit for 30B+, below 4-bit for smaller. */
function passesQuantFloor(entry: EntryInput, build: MacGgufBuild): boolean {
  const q = build.quant.toUpperCase();
  const bits = /Q2|IQ2|PTQ1|IQ1/.test(q) ? 2 : /Q3|IQ3/.test(q) ? 3 : 4;
  const sizeB = entry.memory.totalParamsB ?? entry.memory.activeParamsB;
  if (bits < 3) return false;
  return sizeB >= 30 || bits >= 4;
}

type TierEval = { build: MacGgufBuild; fit: MacFit; ctx: number };

function evaluateTier(entry: EntryInput, builds: MacGgufBuild[], tierGb: MacMemoryTierGb): TierEval[] {
  const useCase = entry.tierUseCase ?? "chat";
  // Rule 10 caps unmeasured linear-attention hybrids; a recorded Mac run lifts the cap.
  const memory: MacArchFacts = { ...entry.memory, hybridLinear: entry.memory.hybridLinear && entry.validation !== "measured_on_mac" };
  const ref = MAC_TIER_REFERENCE_CHIP[tierGb];
  return [...builds]
    .sort((a, b) => a.sizeBytes - b.sizeBytes)
    .filter((b) => passesQuantFloor(entry, b))
    .map((build) => {
      const r = estimateMacFit({
        chip: ref, ramGb: tierGb, useCase,
        model: { ...memory, weightsGb: build.sizeBytes / 1e9, nativeCtx: entry.nativeContext },
      });
      // Rule 8: no coding models on 8 GB.
      const fit: MacFit = tierGb === 8 && useCase === "coding" ? "not_suitable" : r.fit;
      return { build, fit, ctx: fit === "not_suitable" ? 0 : r.practicalCtx };
    });
}

/** Decode range across the tier's chips; a single-chip tier shows the formula's error band below. */
function decodeRange(entry: EntryInput, build: MacGgufBuild, tierGb: MacMemoryTierGb): [number, number] {
  const range = MAC_TIER_CHIPS[tierGb].map((chip) =>
    estimateDecodeTokS(chip, { ...entry.memory, weightsGb: build.sizeBytes / 1e9 }, 4096),
  );
  const lo = Math.min(...range);
  const hi = Math.max(...range);
  return lo === hi ? [Math.round(lo * (1 - SPEED_ERROR) * 10) / 10, hi] : [lo, hi];
}

/**
 * Estimated per-tier plans. Going up a tier never lowers the verdict, the context or the
 * build size: at each tier pick the best verdict, then the largest build, among builds
 * that keep at least the previous tier's verdict and context; otherwise keep the previous
 * tier's build (more memory gives it at least the same context).
 */
export function computeMacTierPlans(entry: EntryInput, builds: MacGgufBuild[]): MacTierPlan[] {
  const plans: MacTierPlan[] = [];
  let prev: TierEval | null = null;
  for (const tierGb of MAC_MEMORY_TIERS_GB) {
    const evals = evaluateTier(entry, builds, tierGb);
    const ok = evals.filter((e) =>
      !prev || (VERDICT_ORDER[e.fit] >= VERDICT_ORDER[prev.fit] && e.ctx >= prev.ctx && e.build.sizeBytes >= prev.build.sizeBytes),
    );
    let pick: TierEval | undefined;
    for (const e of ok) {
      if (e.fit === "not_suitable" && prev && prev.fit !== "not_suitable") continue;
      if (!pick || VERDICT_ORDER[e.fit] > VERDICT_ORDER[pick.fit] || (VERDICT_ORDER[e.fit] === VERDICT_ORDER[pick.fit] && e.fit !== "not_suitable")) pick = e;
    }
    if (!pick) {
      if (prev && prev.fit !== "not_suitable") {
        const same = evals.find((e) => e.build === prev!.build);
        pick = { build: prev.build, fit: prev.fit, ctx: Math.max(prev.ctx, same?.ctx ?? 0) };
      } else {
        const smallest = [...builds].sort((a, b) => a.sizeBytes - b.sizeBytes)[0]!;
        pick = { build: smallest, fit: "not_suitable", ctx: 0 };
      }
    }
    if (pick.fit === "not_suitable") pick = { ...pick, build: [...builds].sort((a, b) => a.sizeBytes - b.sizeBytes)[0]!, ctx: 0 };
    plans.push({
      tierGb,
      quant: pick.build.quant,
      verdict: pick.fit,
      ctx: pick.ctx,
      estDecodeTokS: pick.fit === "not_suitable" ? null : decodeRange(entry, pick.build, tierGb),
    });
    prev = pick;
  }
  return plans;
}

// ------------------------------------------------------------ catalog

/**
 * llama.cpp architectures with a recorded Manthan llama.cpp run on a Mac (any checkpoint).
 *
 * Rule 10 (`hybridLinear`) exists because the gated-DeltaNet Metal path was unproven. That is a
 * property of the architecture and the shipped llama.cpp build, not of one checkpoint size:
 * the pinned build (b11146 / 7fe450e) ships `qwen35` and `qwen35moe` in libllama and a native
 * Metal `GATED_DELTA_NET` kernel in libggml-metal, and Qwen3.5 2B and 4B (`qwen35`) run in
 * production on Mac llama.cpp. So a same-arch sibling (Qwen3.5 9B, Qwen3.8 27B) keeps
 * `validation: static_checked` / `not_tested_on_mac` and its "speed is an estimate" limitation,
 * but is no longer capped at minimum on every tier. Archs with no Mac llama.cpp run
 * (`qwen35moe`, `qwen3next`) stay capped. Decision recorded 2026-11-27.
 */
const LLAMACPP_MAC_PROVEN_ARCHS: ReadonlySet<string> = new Set(
  ENTRIES.filter(
    (e) => e.validation === "measured_on_mac" && (e.runs ?? []).some((r) => r.runtime === "llamacpp" && r.kind !== "published_third_party"),
  ).map((e) => e.llamaArch),
);

/** Lift rule 10 for entries whose llama.cpp arch is proven on Mac (see above). */
export function macArchProvenOnLlamaCpp(llamaArch: string): boolean {
  return LLAMACPP_MAC_PROVEN_ARCHS.has(llamaArch);
}

export const MAC_CATALOG: MacCatalogEntry[] = ENTRIES.map((raw) => {
  const builds = MAC_BUILDS[raw.id];
  if (!builds?.length) throw new Error(`mac-catalog: no builds for ${raw.id}`);
  const e: EntryInput = raw.memory.hybridLinear && macArchProvenOnLlamaCpp(raw.llamaArch)
    ? { ...raw, memory: { ...raw.memory, hybridLinear: false } }
    : raw;
  return { ...e, builds, tiers: computeMacTierPlans(e, builds) };
}).sort((a, b) => (a.rank ?? 999) - (b.rank ?? 999));

const BY_ID = new Map(MAC_CATALOG.map((e) => [e.id, e]));
const BY_PRESET = new Map<string, { entry: MacCatalogEntry; build: MacGgufBuild }>();
for (const entry of MAC_CATALOG) for (const build of entry.builds) for (const pid of build.presetIds ?? []) BY_PRESET.set(pid, { entry, build });

const norm = (id: string) => String(id || "").trim().toLowerCase();

/** Entry by model id, or by any preset id that downloads one of its builds. */
export function getMacCatalogEntry(id: string): MacCatalogEntry | undefined {
  const k = norm(id);
  return BY_ID.get(k) ?? BY_PRESET.get(k)?.entry;
}

/** Customer-visible entries (recommended + available), catalog order. */
export function customerVisibleMacCatalog(): MacCatalogEntry[] {
  return MAC_CATALOG.filter((e) => e.lifecycle === "recommended" || e.lifecycle === "available");
}

/** Mac lifecycle for a model or preset id, or null when the id is not in the Mac catalog. */
export function macLifecycle(id: string): MacCatalogEntry["lifecycle"] | null {
  return getMacCatalogEntry(id)?.lifecycle ?? null;
}

/** Build the catalog plans for a tier (largest tier at or below `tierGb`); null when not suitable. */
export function macBuildForTier(id: string, tierGb: number): MacGgufBuild | null {
  const entry = getMacCatalogEntry(id);
  if (!entry) return null;
  let plan: MacTierPlan | undefined;
  for (const p of entry.tiers) if (p.tierGb <= tierGb) plan = p;
  if (!plan || plan.verdict === "not_suitable") return null;
  return entry.builds.find((b) => b.quant === plan!.quant) ?? null;
}

/** Map a preset id (including legacy variants such as `*-iq3`) to its catalog build. */
export function macBuildForPresetId(presetId: string): { entryId: string; build: MacGgufBuild } | null {
  const hit = BY_PRESET.get(norm(presetId));
  return hit ? { entryId: hit.entry.id, build: hit.build } : null;
}

/** First preset id that downloads `build` (what the agent is started with). */
export function macPresetIdForBuild(build: MacGgufBuild): string | null {
  return build.presetIds?.[0] ?? null;
}

/** Pinned download URL for a build (`resolve/<sha>/<file>`). */
export function macBuildUrl(build: Pick<MacGgufBuild, "hfRepo" | "revision" | "file">): string {
  return `https://huggingface.co/${build.hfRepo}/resolve/${build.revision}/${build.file}`;
}
