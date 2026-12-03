# JS and Rust use the shared refit scenarios in
# parity/fixtures/estimator_roles_refits.json. R ships this small source mirror.
estimator_role_refits <- list(
  "aom_pop.pop_pls" = list(predict = c(0.3235688109838726, 1.9590972773695354, -1.112161987138823, -3.2717789390010266, 1.8414220850946186, -2.573852692994513, 0.10272728106075246, 2.5173157351104782, 0.41505399838079926, 1.3898077249533614, 1.86543203672406, 0.24612010419739128)),
  "models.multiblock.o2pls" = list(
    params = list(n_predictive = 2L, n_x_orthogonal = 0L, n_y_orthogonal = 0L),
    x_train = matrix(c(-1, -1, -1, -1, 1, -1, -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 1, -1, 1, 1, 1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, -1, 1, -1, -1, 1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1, 1), nrow = 16, byrow = TRUE),
    y_train = matrix(c(-1, -2, -2, 0, 1, -2, 0, 2, -1, 2, 0, -2, 1, 2, 2, 0, -1, -2, -2, 0, 1, -2, 0, 2, -1, 2, 0, -2, 1, 2, 2, 0, -1, -2, -2, 0, 1, -2, 0, 2, -1, 2, 0, -2, 1, 2, 2, 0, -1, -2, -2, 0, 1, -2, 0, 2, -1, 2, 0, -2, 1, 2, 2, 0), nrow = 16, byrow = TRUE),
    x_test = matrix(c(0.25, -2, 7, -4, 2, 1, -1, 0.25, -3, 4, 9, 10), nrow = 3, byrow = TRUE),
    predict = matrix(c(0.25, -4, -1.75, 2.25, 2, 2, 3, 1, -3, 8, 1, -7), nrow = 3, byrow = TRUE)
  )
)
