library(lme4)
library(dplyr)
library(readr)
library(broom.mixed)

df <- read_csv("copco_reading measures.csv")

df <- df %>%
  mutate(
    reader = RECORDING_SESSION_LABEL,
    #reader = reader,
    sentence = as.factor(sentenceid),
    wl = as.numeric(WORD_LEN),
    lfreq = as.numeric(lexical_freq),
    surp = as.numeric(surprisal),
    dysl = as.factor(dyslexia),
    native = as.factor(L1),
    regression_rate = as.integer(regression_rate),
    skipping_rate = as.integer(skipping_rate),
    first_pass_fix_count = as.integer(first_pass_fix_count),
    total_fix_count = as.integer(total_fix_count)
  ) %>%
  filter(
    !is.na(reader),
    !is.na(sentence),
    !is.na(wl),
    !is.na(lfreq),
    !is.na(surp),
    !is.na(dysl),
    !is.na(native)
  ) %>%
  mutate(
    wl = scale(wl)[, 1],
    lfreq = scale(lfreq)[, 1],
    surp = scale(surp)[, 1]
  )

m_fpr <- glmer(
  regression_rate ~ wl + lfreq + surp + dysl + native + (1 | reader)+ (1 | sentence),
  data = df,
  family = binomial,
  control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun =
                                                                2e5)))

m_sr <- glmer(
  skipping_rate ~ wl + lfreq + surp + dysl + native + (1 | reader)+(1 | sentence),
  data = df,
  family = binomial,
  control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun =
                                                               2e5))
)

m_ffc <-glmer(
  first_pass_fix_count ~ wl + lfreq + surp + dysl + native + (1 | reader)+(1 | sentence),
  data = df,
  family = poisson,
  control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun =
                                                               2e5))
)

m_tfc <- glmer(
  total_fix_count ~ wl + lfreq + surp + dysl + native + (1 | reader) +(1 | sentence),
  data = df,
  family = poisson,
  control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun =
                                                               2e5))
)

results <- bind_rows(
  tidy(m_fpr, effects = "fixed") %>% mutate(measure = "FPR"),
  tidy(m_sr, effects = "fixed") %>% mutate(measure = "SR"),
  tidy(m_ffc, effects = "fixed") %>% mutate(measure = "FFC"),
  tidy(m_tfc, effects = "fixed") %>% mutate(measure = "TFC")
)

write_csv(results, "copco_psycholinguistic_lmm_results.csv")


df <- read_csv('celer_reading_measures.csv')

df <- df %>%
  mutate(
    reader = DATA_FILE,
    sentence = as.factor(sentenceid),
    wl = as.numeric(WORD_LEN),
    lfreq = as.numeric(lexical_freq),
    surp = as.numeric(SURP_GPT2),
    native = as.factor(L1),
    regression_rate = as.integer(regression_rate),
    skipping_rate = as.integer(skipping_rate),
    first_pass_fix_count =
      as.integer(first_pass_fix_count),
    total_fix_count = as.integer(total_fix_count)
  ) %>%
  filter(
    !is.na(reader),
    !is.na(sentence),
    !is.na(wl),
    !is.na(lfreq),
    !is.na(surp),
    !is.na(native)
  ) %>%
  mutate(
    wl = scale(wl)[, 1],
    lfreq = scale(lfreq)[, 1],
    surp = scale(surp)[, 1]
  )

m_fpr <- glmer(
  regression_rate ~ wl + lfreq + surp + native +
    (1 | reader)+ (1 | sentence),
  data = df,
  family = binomial,
  control = glmerControl(optimizer = "bobyqa",
                         optCtrl = list(maxfun = 2e5))
)

m_sr <- glmer(
  skipping_rate ~ wl + lfreq + surp + native + (1
                                                | reader) + (1 | sentence) , #+(1 | sentenceid)
  data = df,
  family = binomial,
  control = glmerControl(optimizer = "bobyqa",
                         optCtrl = list(maxfun = 2e5))
)

m_ffc <- glmer(
  first_pass_fix_count ~ wl + lfreq + surp +
    native + (1 | reader) + (1 | sentence),  #+(1 | sentenceid)
  data = df,
  family = poisson,
  control = glmerControl(optimizer = "bobyqa",
                         optCtrl = list(maxfun = 2e5))
)

m_tfc <- glmer(
  total_fix_count ~ wl + lfreq + surp + native +
    (1 | reader) + (1 | sentence),  #+(1 | sentenceid)
  data = df,
  family = poisson,
  control = glmerControl(optimizer = "bobyqa",
                         optCtrl = list(maxfun = 2e5))
)

results <- bind_rows(
  tidy(m_fpr, effects = "fixed") %>%
    mutate(measure = "FPR"),
  tidy(m_sr, effects = "fixed") %>% mutate(measure
                                           = "SR"),
  tidy(m_ffc, effects = "fixed") %>%
    mutate(measure = "FFC"),
  tidy(m_tfc, effects = "fixed") %>%
    mutate(measure = "TFC")
)

write_csv(results,
          "celer_psycholinguistic_lmm_results.csv")
