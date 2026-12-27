// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

#ifndef PINN_MCU_HPP
#define PINN_MCU_HPP
#include "pinn.h"

class PinnModel {
    const uint8_t *blob_;
    size_t bytes_;
    float *work_;
    size_t nw_;
    pinn_info_t info_;
    int32_t status_;

public:
    PinnModel(const uint8_t *blob, size_t bytes, float *work, size_t nw)
        : blob_(blob), bytes_(bytes), work_(work), nw_(nw), info_(), status_(PINN_OK) {
        status_ = pinn_info(blob_, bytes_, &info_);
        if (status_ == PINN_OK && nw_ < info_.workspace) status_ = PINN_SIZE;
    }
    int32_t status() const { return status_; }
    const pinn_info_t &info() const { return info_; }

    int32_t forward(const float *x, size_t nx, float *y, size_t ny) {
        return status_ != PINN_OK ? status_ : pinn_forward(blob_, bytes_, x, nx, work_, nw_, y, ny);
    }
    int32_t jet(const float *x, size_t nx, size_t coord,
                float *u, float *du, float *ddu, size_t no) {
        return status_ != PINN_OK ? status_
             : pinn_jet(blob_, bytes_, x, nx, coord, work_, nw_, u, du, ddu, no);
    }
};

class PinnTrainer {
    uint8_t *blob_;
    size_t bytes_;
    pinn_config_t cfg_;
    pinn_train_size_t sizes_;
    float *persistent_;
    size_t npers_;
    float *scratch_;
    size_t ns_;
    int32_t status_;

public:
    PinnTrainer(uint8_t *blob, size_t bytes, pinn_config_t cfg,
                float *persistent, size_t npers, float *scratch, size_t ns)
        : blob_(blob), bytes_(bytes), cfg_(cfg), sizes_(),
          persistent_(persistent), npers_(npers), scratch_(scratch), ns_(ns),
          status_(PINN_OK) {
        status_ = pinn_train_size(blob_, bytes_, cfg_, &sizes_);
        if (status_ == PINN_OK && (npers_ != sizes_.persistent || ns_ < sizes_.scratch))
            status_ = PINN_SIZE;
    }
    int32_t status() const { return status_; }
    const pinn_train_size_t &sizes() const { return sizes_; }

    int32_t reset() {
        return npers_ == 0 ? PINN_OK : pinn_reset(persistent_, npers_);
    }
    int32_t train_pde(pinn_pde_t pde, const float *xs, size_t nxs,
                      const pinn_point_t *points, size_t np, float lr, pinn_terms_t &terms) {
        return status_ != PINN_OK ? status_
             : pinn_train_pde(blob_, bytes_, pde, xs, nxs, points, np, cfg_, lr,
                              persistent_, npers_, scratch_, ns_, &terms);
    }
};

#endif
