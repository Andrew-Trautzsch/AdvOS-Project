# Benchmarking data for experiments

The "long" system prompts to be utilized for the research question are in `system-prompts.json`. There are 4 sizes, measured by word (since token count varies by what encoding the model uses). 

```raw-benchmarks``` contains json files for the prompts corresponding to each of the four datasets (**NOTE** these are unprocessed, they will be converted into proper standardized formats for our benchmarks). The benchmarks in there are: GSM8K, IFeval, HumanEval and BBH.