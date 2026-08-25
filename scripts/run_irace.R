#!/usr/bin/env Rscript
# Runs irace tuning (docs/08 sec E1) using configs/irace/{scenario,parameters}.txt
# and configs/irace/instances-train.txt. Writes the best configuration found
# to results/irace/best_config.yaml, in the same key: value shape as
# configs/experiment/*.yaml so it can be dropped in directly.

library(irace)

scenario <- readScenario(
  filename = "configs/irace/scenario.txt",
  scenario = defaultScenario()
)
scenario <- checkScenario(scenario)

irace(scenario = scenario)

# Reload from the just-written logFile rather than trust irace()'s direct
# return value's shape, since the logFile's `iraceResults` object is what
# getFinalElites() is documented against.
load(scenario$logFile)
best <- removeConfigurationsMetaData(getFinalElites(iraceResults = iraceResults, n = 1))
cat("\n=== Best configuration ===\n")
print(best)

# Write as YAML, translating irace's column names back to GAConfig field names
# and coercing "true"/"false" strings to actual booleans.
lines <- c()
for (name in names(best)) {
  if (name %in% c(".ID.", ".PARENT.")) next
  value <- best[[1, name]]
  if (is.na(value)) next
  if (is.character(value) && value %in% c("true", "false")) {
    lines <- c(lines, sprintf("%s: %s", name, value))
  } else if (is.numeric(value) && value == round(value) && !(name %in% c("p_mutation", "crossover_rate", "p_ls", "target_feasible_frac"))) {
    lines <- c(lines, sprintf("%s: %d", name, as.integer(value)))
  } else {
    lines <- c(lines, sprintf("%s: %s", name, value))
  }
}
writeLines(lines, "results/irace/best_config.yaml")
cat("\nWrote results/irace/best_config.yaml\n")
