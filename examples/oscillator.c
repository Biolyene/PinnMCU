// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT
//
// Dual C11 / C++11 example solving the damped harmonic oscillator with PinnMCU static lib.

#include <math.h>
#include <stdio.h>
#include <stdint.h>
#ifdef __cplusplus
#include "PinnMCU.hpp"
#else
#include "pinn.h"
#endif

static float exact_sol(float t, float omega0, float zeta) {
    float wd = omega0 * sqrtf(1.0f - zeta * zeta);
    return expf(-zeta * omega0 * t) * (cosf(wd * t) + (zeta * omega0 / wd) * sinf(wd * t));
}

int main(void) {
    static uint8_t blob[1024];
    static float persistent[600];
    static float scratch[1024];
    static float xs[27];
    static pinn_point_t pts[27];
    size_t written = 0;

    int32_t rc = pinn_init(1, 12, 1, 2, PINN_TANH, 7, blob, sizeof(blob), &written);
    if (rc != PINN_OK) return rc;

    const float omega0 = 2.0f, zeta = 0.25f;
    for (int k = 0; k < 25; ++k) {
        xs[k] = 2.0f * (float)(k + 1) / 25.0f;
        pts[k].kind = PINN_PT_RESIDUAL;
        pts[k].coord = 0;
        pts[k].weight = 1.0f / 25.0f;
        pts[k].target = 0.0f;
    }
    xs[25] = 0.0f; pts[25].kind = PINN_PT_VALUE;  pts[25].coord = 0; pts[25].weight = 10.0f; pts[25].target = 1.0f;
    xs[26] = 0.0f; pts[26].kind = PINN_PT_DERIV1; pts[26].coord = 0; pts[26].weight = 4.0f;  pts[26].target = 0.0f;

    pinn_config_t cfg = { PINN_FULL, PINN_ADAM, 5.0f };
    pinn_pde_t pde = { PINN_PDE_DAMPED_OSC, omega0, zeta };
    pinn_terms_t terms = {0};

#ifdef __cplusplus
    pinn_train_size_t sz = {0};
    rc = pinn_train_size(blob, written, cfg, &sz);
    if (rc != PINN_OK) return rc;
    PinnTrainer trainer(blob, written, cfg, persistent, sz.persistent, scratch, sz.scratch);
    if (trainer.status() != PINN_OK) return trainer.status();
    for (int step = 0; step < 2500; ++step) {
        float lr = step < 1200 ? 0.01f : 0.003f;
        rc = trainer.train_pde(pde, xs, 27, pts, 27, lr, terms);
        if (rc != PINN_OK) return rc;
    }
    PinnModel model(blob, written, scratch, 1024);
    if (model.status() != PINN_OK) return model.status();
#else
    pinn_train_size_t sz = {0};
    rc = pinn_train_size(blob, written, cfg, &sz);
    if (rc != PINN_OK) return rc;
    for (int step = 0; step < 2500; ++step) {
        float lr = step < 1200 ? 0.01f : 0.003f;
        rc = pinn_train_pde(blob, written, pde, xs, 27, pts, 27, cfg, lr,
                            persistent, sz.persistent, scratch, sz.scratch, &terms);
        if (rc != PINN_OK) return rc;
    }
#endif

    float mse = 0.0f;
    for (int k = 0; k <= 20; ++k) {
        float t = 2.0f * (float)k / 20.0f;
        float y = 0.0f;
#ifdef __cplusplus
        rc = model.forward(&t, 1, &y, 1);
#else
        rc = pinn_forward(blob, written, &t, 1, scratch, 1024, &y, 1);
#endif
        if (rc != PINN_OK) return rc;
        float e = y - exact_sol(t, omega0, zeta);
        mse += e * e;
    }
    printf("C/C++ PINN final loss=%.5e RMSE=%.5f\n", terms.total, sqrtf(mse / 21.0f));
    return isfinite(mse) && mse / 21.0f < 0.05f * 0.05f ? 0 : 1;
}
