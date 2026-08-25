#!/usr/bin/env Rscript
# Round 2 irace tuning: real 60s budget (set via IRACE_TUNING_BUDGET_S env
# var, read by scripts/irace_target_runner.py), use_subpops_and_adaptive
# excluded from the search space (configs/irace/parameters_v2.txt). See
# configs/irace/parameters_v2.txt's header comment for the full rationale.

library(irace)

scenario <- readScenario(
  filename = "configs/irace/scenario_v2.txt",
  scenario = defaultScenario()
)
scenario <- checkScenario(scenario)

irace(scenario = scenario)

load(scenario$logFile)
best <- removeConfigurationsMetaData(getFinalElites(iraceResults = iraceResults, n = 1))
cat("\n=== Best configuration (round 2) ===\n")
print(best)

lines <- c()
for (name in names(best)) {
  if (name %in% c(".ID.", ".PARENT.")) next
  value <- best[[1, name]]
  if (is.na(value)) next
  if (is.character(value) && value %in% c("true", "false")) {
    lines <- c(lines, sprintf("%s: %s", name, value))
  } else if (is.numeric(value) && value == round(value) && !(name %in% c("p_mutation", "crossover_rate", "p_ls"))) {
    lines <- c(lines, sprintf("%s: %d", name, as.integer(value)))
  } else {
    lines <- c(lines, sprintf("%s: %s", name, value))
  }
}
writeLines(lines, "results/irace/best_config_v2.yaml")
cat("\nWrote results/irace/best_config_v2.yaml\n")
