// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

#![cfg_attr(any(target_os = "none", panic = "abort"), no_std)]
//! Static library C ABI boundary. See `bindings/c/pinn.h` for the complete pointer contract.

use core::{mem::size_of, ptr, slice};
use pinn_core::pde::{Pde, PdePoint, PdeTerms, PointKind};
use pinn_core::{
    init_model, Activation, Error, Model, Optimizer, Shape, TrainConfig, TrainSize, Trainable,
};

#[cfg(all(not(test), any(target_os = "none", panic = "abort")))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

// Precompiled `core` for hosted targets (e.g. x86_64-pc-windows-gnu) emits a
// `.xdata` reference to `rust_eh_personality` even when built with `panic="abort"`.
#[cfg(all(not(test), not(target_os = "none"), panic = "abort"))]
#[no_mangle]
extern "C" fn rust_eh_personality() {}

#[repr(C)]
pub struct PinnInfo {
    pub inputs: usize,
    pub hidden: usize,
    pub outputs: usize,
    pub layers: usize,
    pub activation: u32,
    pub parameters: usize,
    pub workspace: usize,
    pub jet_workspace: usize,
}

#[repr(C)]
pub struct PinnConfig {
    pub trainable: u32,
    pub optimizer: u32,
    pub clip: f32,
}

impl PinnConfig {
    fn parse(self) -> Result<TrainConfig, Error> {
        Ok(TrainConfig {
            trainable: match self.trainable {
                0 => Trainable::Full,
                1 => Trainable::Readout,
                2 => Trainable::Cell,
                _ => return Err(Error::Format),
            },
            optimizer: match self.optimizer {
                0 => Optimizer::Sgd,
                1 => Optimizer::Momentum,
                2 => Optimizer::Adam,
                _ => return Err(Error::Format),
            },
            clip: self.clip,
        })
    }
}

#[repr(C)]
pub struct PinnPde {
    /// 0=Harmonic1d, 1=DampedOscillator, 2=Poisson1d, 3=Advection1d, 4=Heat1d, 5=Burgers1d
    pub kind: u32,
    pub p0: f32,
    pub p1: f32,
}

impl PinnPde {
    fn parse(self) -> Result<Pde, Error> {
        match self.kind {
            0 => Ok(Pde::Harmonic1d { omega: self.p0 }),
            1 => Ok(Pde::DampedOscillator {
                omega0: self.p0,
                zeta: self.p1,
            }),
            2 => Ok(Pde::Poisson1d),
            3 => Ok(Pde::Advection1d { c: self.p0 }),
            4 => Ok(Pde::Heat1d { alpha: self.p0 }),
            5 => Ok(Pde::Burgers1d { nu: self.p0 }),
            _ => Err(Error::Format),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PinnPoint {
    /// 0=Value, 1=Deriv1, 2=Deriv2, 3=Residual
    pub kind: u32,
    pub coord: u32,
    pub weight: f32,
    pub target: f32,
}

impl PinnPoint {
    fn parse(self) -> Result<PdePoint, Error> {
        let kind = match self.kind {
            0 => PointKind::Value,
            1 => PointKind::Deriv1,
            2 => PointKind::Deriv2,
            3 => PointKind::Residual,
            _ => return Err(Error::Format),
        };
        Ok(PdePoint {
            kind,
            coord: self.coord as usize,
            weight: self.weight,
            target: self.target,
        })
    }
}

type Range = (usize, usize);

fn region<T>(p: *const T, len: usize) -> Result<Range, Error> {
    if p.is_null() || !p.is_aligned() || len > isize::MAX as usize / size_of::<T>() {
        return Err(Error::Buffer);
    }
    let start = p as usize;
    Ok((
        start,
        start
            .checked_add(len * size_of::<T>())
            .ok_or(Error::Buffer)?,
    ))
}

fn overlaps(a: Range, b: Range) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn disjoint(writes: &[Range], reads: &[Range]) -> Result<(), Error> {
    for (j, &a) in writes.iter().enumerate() {
        if writes[..j].iter().chain(reads).any(|&b| overlaps(a, b)) {
            return Err(Error::Buffer);
        }
    }
    Ok(())
}

fn status(res: Result<(), Error>) -> i32 {
    res.map_or_else(|e| e as i32, |_| 0)
}

/// # Safety
/// `data` must be readable for `len` bytes and `info` writable for one `PinnInfo`.
#[no_mangle]
pub unsafe extern "C" fn pinn_info(data: *const u8, len: usize, info: *mut PinnInfo) -> i32 {
    status((|| {
        disjoint(&[region(info, 1)?], &[region(data, len)?])?;
        let m = Model::from_bytes(slice::from_raw_parts(data, len))?;
        m.validate()?;
        let s = m.shape();
        info.write(PinnInfo {
            inputs: s.inputs,
            hidden: s.hidden,
            outputs: s.outputs,
            layers: s.layers,
            activation: s.activation as u32,
            parameters: m.parameter_count(),
            workspace: s.workspace_len(),
            jet_workspace: s.jet_workspace_len(),
        });
        Ok(())
    })())
}

/// # Safety
/// `dst` must be writable for `bytes` bytes; `written` must be a disjoint writable `usize`.
#[no_mangle]
pub unsafe extern "C" fn pinn_init(
    inputs: usize,
    hidden: usize,
    outputs: usize,
    layers: usize,
    activation: u32,
    seed: u32,
    dst: *mut u8,
    bytes: usize,
    written: *mut usize,
) -> i32 {
    status((|| {
        disjoint(&[region(dst, bytes)?, region(written, 1)?], &[])?;
        let act = if activation <= u8::MAX as u32 {
            Activation::from_u8(activation as u8)?
        } else {
            return Err(Error::Format);
        };
        let shape = Shape {
            inputs,
            hidden,
            outputs,
            layers,
            activation: act,
        };
        let n = init_model(shape, seed, slice::from_raw_parts_mut(dst, bytes))?;
        written.write(n);
        Ok(())
    })())
}

/// # Safety
/// `buf` must be writable for `n` floats.
#[no_mangle]
pub unsafe extern "C" fn pinn_reset(buf: *mut f32, n: usize) -> i32 {
    status(region(buf, n).map(|_| ptr::write_bytes(buf, 0, n)))
}

/// # Safety
/// All pointers must be valid, aligned, and writable outputs disjoint from all other buffers.
#[no_mangle]
pub unsafe extern "C" fn pinn_forward(
    data: *const u8,
    len: usize,
    x: *const f32,
    nx: usize,
    work: *mut f32,
    nw: usize,
    output: *mut f32,
    no: usize,
) -> i32 {
    status((|| {
        disjoint(
            &[region(work, nw)?, region(output, no)?],
            &[region(data, len)?, region(x, nx)?],
        )?;
        let m = Model::from_bytes(slice::from_raw_parts(data, len))?;
        if no != m.shape().outputs {
            return Err(Error::Size);
        }
        let values = m.forward(
            slice::from_raw_parts(x, nx),
            slice::from_raw_parts_mut(work, nw),
        )?;
        ptr::copy_nonoverlapping(values.as_ptr(), output, no);
        Ok(())
    })())
}

/// # Safety
/// All pointers must be valid, aligned, and writable outputs disjoint from all other buffers.
#[no_mangle]
pub unsafe extern "C" fn pinn_jet(
    data: *const u8,
    len: usize,
    x: *const f32,
    nx: usize,
    coord: usize,
    work: *mut f32,
    nw: usize,
    u: *mut f32,
    du: *mut f32,
    ddu: *mut f32,
    no: usize,
) -> i32 {
    status((|| {
        disjoint(
            &[
                region(work, nw)?,
                region(u, no)?,
                region(du, no)?,
                region(ddu, no)?,
            ],
            &[region(data, len)?, region(x, nx)?],
        )?;
        let m = Model::from_bytes(slice::from_raw_parts(data, len))?;
        m.forward_jet(
            slice::from_raw_parts(x, nx),
            coord,
            slice::from_raw_parts_mut(work, nw),
            slice::from_raw_parts_mut(u, no),
            slice::from_raw_parts_mut(du, no),
            slice::from_raw_parts_mut(ddu, no),
        )
    })())
}

/// # Safety
/// `data` readable, `out` disjoint writable `TrainSize`.
#[no_mangle]
pub unsafe extern "C" fn pinn_train_size(
    data: *const u8,
    len: usize,
    cfg: PinnConfig,
    out: *mut TrainSize,
) -> i32 {
    status((|| {
        disjoint(&[region(out, 1)?], &[region(data, len)?])?;
        let m = Model::from_bytes(slice::from_raw_parts(data, len))?;
        out.write(m.train_size(cfg.parse()?)?);
        Ok(())
    })())
}

/// # Safety
/// All pointers valid and aligned; writable buffers disjoint from each other and inputs.
#[no_mangle]
pub unsafe extern "C" fn pinn_backward_jet(
    data: *const u8,
    len: usize,
    x: *const f32,
    nx: usize,
    coord: usize,
    gu: *const f32,
    gdu: *const f32,
    gddu: *const f32,
    no: usize,
    work: *mut f32,
    nw: usize,
    result: *mut f32,
) -> i32 {
    status((|| {
        disjoint(
            &[region(work, nw)?, region(result, 1)?],
            &[
                region(data, len)?,
                region(x, nx)?,
                region(gu, no)?,
                region(gdu, no)?,
                region(gddu, no)?,
            ],
        )?;
        let m = Model::from_bytes(slice::from_raw_parts(data, len))?;
        let val = m.backward_jet(
            slice::from_raw_parts(x, nx),
            coord,
            slice::from_raw_parts(gu, no),
            slice::from_raw_parts(gdu, no),
            slice::from_raw_parts(gddu, no),
            slice::from_raw_parts_mut(work, nw),
        )?;
        result.write(val);
        Ok(())
    })())
}

/// # Safety
/// `data` and `grad` must be valid, aligned, and disjoint.
#[no_mangle]
pub unsafe extern "C" fn pinn_apply(
    data: *mut u8,
    len: usize,
    grad: *const f32,
    np: usize,
    lr: f32,
) -> i32 {
    status((|| {
        disjoint(&[region(data, len)?], &[region(grad, np)?])?;
        pinn_core::pinn_apply(
            slice::from_raw_parts_mut(data, len),
            slice::from_raw_parts(grad, np),
            lr,
        )
    })())
}

/// # Safety
/// All buffers must be valid, aligned, and initialized (except `terms`, write-only).
/// Writable buffers must be disjoint from each other and all inputs.
/// Converts 1 to 256 descriptors in a fixed stack buffer, then commits one batch update.
/// The caller must reserve stack space for 256 native PdePoint values.
#[no_mangle]
pub unsafe extern "C" fn pinn_train_pde(
    data: *mut u8,
    len: usize,
    pde: PinnPde,
    xs: *const f32,
    nxs: usize,
    points: *const PinnPoint,
    np: usize,
    cfg: PinnConfig,
    lr: f32,
    persistent: *mut f32,
    npers: usize,
    scratch: *mut f32,
    ns: usize,
    terms: *mut PdeTerms,
) -> i32 {
    status((|| {
        disjoint(
            &[
                region(data, len)?,
                region(persistent, npers)?,
                region(scratch, ns)?,
                region(terms, 1)?,
            ],
            &[region(xs, nxs)?, region(points, np)?],
        )?;
        const MAX_C_POINTS: usize = 256;
        if np == 0 || np > MAX_C_POINTS {
            return Err(Error::Size);
        }
        let mut parsed = [PdePoint::value(0.0, 0.0); MAX_C_POINTS];
        let raw = slice::from_raw_parts(points, np);
        for (dst, src) in parsed[..np].iter_mut().zip(raw) {
            *dst = src.parse()?;
        }
        let out = pinn_core::pinn_train_pde(
            slice::from_raw_parts_mut(data, len),
            pde.parse()?,
            slice::from_raw_parts(xs, nxs),
            &parsed[..np],
            cfg.parse()?,
            lr,
            slice::from_raw_parts_mut(persistent, npers),
            slice::from_raw_parts_mut(scratch, ns),
        )?;
        terms.write(out);
        Ok(())
    })())
}
