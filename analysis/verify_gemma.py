import sys
sys.path.insert(0, "scripts")
import data_value_experiment as dv

spec = dv.MODELS["gemma_lora"]
print("gemma base  :", spec["base"])
print("gemma loader:", spec["loader"], "->", dv.CAUSAL_LOADERS[spec["loader"]])
print("qwen loader :", dv.CAUSAL_LOADERS[dv.MODELS["llm_lora"].get("loader", "causal")])
print("strip empty :", dv.strip_reasoning("<|channel>thought\n<channel|> Servus"))
print("strip full  :", dv.strip_reasoning("<|channel>thought\nwhy\n<channel|> Griass di"))
print("clean       :", dv.strip_reasoning("Griass di"))
