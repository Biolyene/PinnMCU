// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

#ifndef PINN_MCU_H
#define PINN_MCU_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum {
    PINN_OK = 0,
    PINN_BUFFER = -1,
    PINN_FORMAT = -2,
    PINN_SIZE = -3,
    PINN_NUMERIC = -4,
    PINN_STATE = -5
};

enum { PINN_TANH = 0, PINN_SIN = 1, PINN_SILU = 2 };
enum { PINN_FULL = 0, PINN_READOUT = 1, PINN_CELL = 2 };
enum { PINN_SGD = 0, PINN_MOMENTUM = 1, PINN_ADAM = 2 };
enum {
    PINN_PDE_HARMONIC_1D = 0,
    PINN_PDE_DAMPED_OSC = 1,
    PINN_PDE_POISSON_1D = 2,
    PINN_PDE_ADVECTION_1D = 3,
    PINN_PDE_HEAT_1D = 4,
    PINN_PDE_BURGERS_1D = 5
};
enum {
    PINN_PT_VALUE = 0,
    PINN_PT_DERIV1 = 1,
    PINN_PT_DERIV2 = 2,
    PINN_PT_RESIDUAL = 3
};

typedef struct {
    size_t inputs, hidden, outputs, layers;
    uint32_t activation;
    size_t parameters, workspace, jet_workspace;
} pinn_info_t;

typedef struct {
    uint32_t trainable, optimizer;
    float clip;
} pinn_config_t;

typedef struct {
    size_t scratch, persistent, parameters;
} pinn_train_size_t;

typedef struct {
    uint32_t kind;
    float p0, p1;
} pinn_pde_t;

typedef struct {
    uint32_t kind, coord;
    float weight, target;
} pinn_point_t;

typedef struct {
    float total, data_loss, pde_loss, grad_p0, grad_p1;
} pinn_terms_t;

/* Blob lengths count bytes. np counts points in pinn_train_pde and gradient
 * elements in pinn_apply. Float buffer lengths count float elements.
 * All pointers must be valid, naturally aligned and non-null, even for
 * zero-length buffers. Initialize input and workspace storage. Writes
 * must be disjoint from each other and from every read-only input.
 * The PDE bridge allocates space for 256 point descriptors on the stack. */
int32_t pinn_info(const uint8_t *blob, size_t bytes, pinn_info_t *info);
int32_t pinn_init(size_t inputs, size_t hidden, size_t outputs, size_t layers,
                  uint32_t activation, uint32_t seed, uint8_t *dst, size_t bytes,
                  size_t *written);
int32_t pinn_reset(float *buf, size_t n);

int32_t pinn_forward(const uint8_t *blob, size_t bytes, const float *x, size_t nx,
                     float *work, size_t nw, float *output, size_t no);

int32_t pinn_jet(const uint8_t *blob, size_t bytes, const float *x, size_t nx,
                 size_t coord, float *work, size_t nw,
                 float *u, float *du, float *ddu, size_t no);

int32_t pinn_train_size(const uint8_t *blob, size_t bytes,
                        pinn_config_t cfg, pinn_train_size_t *out);

int32_t pinn_backward_jet(const uint8_t *blob, size_t bytes,
                          const float *x, size_t nx, size_t coord,
                          const float *gu, const float *gdu, const float *gddu, size_t no,
                          float *work, size_t nw, float *result);

int32_t pinn_apply(uint8_t *blob, size_t bytes, const float *grad, size_t np, float lr);

/* Composite PDE + IC/BC/data batch step (up to 256 points per call). */
int32_t pinn_train_pde(uint8_t *blob, size_t bytes, pinn_pde_t pde,
                       const float *xs, size_t nxs,
                       const pinn_point_t *points, size_t np,
                       pinn_config_t cfg, float lr,
                       float *persistent, size_t npers,
                       float *scratch, size_t ns,
                       pinn_terms_t *terms);

#ifdef __cplusplus
}
#endif
#endif
