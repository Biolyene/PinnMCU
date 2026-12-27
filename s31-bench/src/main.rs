//! Volatile RAM-only bare-metal PinnMCU training & inference benchmark for ESP32-S31.
//! Zero flash writes. Loaded directly into SRAM at 0x2F004000 via esptool mem_begin/mem_finish.
#![no_std]
#![no_main]

use core::arch::{asm, global_asm};
use core::fmt::{self, Write};
use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};
use pinn_core::{
    init_model, pinn_train_pde, Activation, Model, Optimizer, Pde, PdePoint, Shape, TrainConfig,
    Trainable,
};

const UART0_FIFO: *mut u32 = 0x2038_A000 as *mut u32;
const UART0_STATUS: *const u32 = 0x2038_A01C as *const u32;
const UART0_DATE: *const u32 = 0x2038_A08C as *const u32;

const LP_WDT_CFG0: *mut u32 = 0x2080_1000 as *mut u32;
const LP_WDT_PROT: *mut u32 = 0x2080_1018 as *mut u32;
const LP_WDT_WKEY: u32 = 0x50D8_3AA1;

const FPU: usize = cfg!(hard_float) as usize;
global_asm!(
    ".section .init, \"ax\"",
    ".global _start",
    "_start:",
    "csrci mstatus, 8",
    "csrw mie, zero",
    "li t0, 0x6000",
    "csrc mstatus, t0",
    ".if {hard}",
    "csrs mstatus, t0",
    "csrw 0x003, zero",
    ".endif",
    "la sp, __stack_top",
    "la t0, __bss_start",
    "la t1, __bss_end",
    "1:",
    "bgeu t0, t1, 2f",
    "sw zero, 0(t0)",
    "addi t0, t0, 4",
    "j 1b",
    "2:",
    "call rust_main",
    "3:",
    "wfi",
    "j 3b",
    hard = const FPU,
);

struct Uart;

impl Uart {
    #[inline]
    fn putc(b: u8) {
        unsafe {
            while ((read_volatile(UART0_STATUS) >> 16) & 0xFF) >= 120 {}
            write_volatile(UART0_FIFO, b as u32);
        }
    }

    fn flush() {
        unsafe { while ((read_volatile(UART0_STATUS) >> 16) & 0xFF) != 0 {} }
    }
}

impl Write for Uart {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for b in s.bytes() {
            if b == b'\n' {
                Self::putc(b'\r');
            }
            Self::putc(b);
        }
        Ok(())
    }
}

macro_rules! uprintln {
    ($($arg:tt)*) => {{
        let _ = writeln!(Uart, $($arg)*);
        Uart::flush();
    }};
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    uprintln!("PANIC: {}", info);
    loop {
        unsafe { asm!("wfi") };
    }
}

#[inline]
fn read_mcycle64() -> u64 {
    loop {
        let hi1: u32;
        let lo: u32;
        let hi2: u32;
        unsafe {
            asm!("csrr {}, mcycleh", out(reg) hi1, options(nostack));
            asm!("csrr {}, mcycle", out(reg) lo, options(nostack));
            asm!("csrr {}, mcycleh", out(reg) hi2, options(nostack));
        }
        if hi1 == hi2 {
            return ((hi1 as u64) << 32) | (lo as u64);
        }
    }
}

#[inline]
fn read_csr_misa() -> u32 {
    let v: u32;
    unsafe {
        asm!("csrr {}, misa", out(reg) v, options(nostack));
    }
    v
}

#[inline]
fn read_csr_mhartid() -> u32 {
    let v: u32;
    unsafe {
        asm!("csrr {}, mhartid", out(reg) v, options(nostack));
    }
    v
}

#[inline]
fn read_csr_mvendorid() -> u32 {
    let v: u32;
    unsafe {
        asm!("csrr {}, mvendorid", out(reg) v, options(nostack));
    }
    v
}

#[inline]
fn disable_lp_wdt() {
    unsafe {
        write_volatile(LP_WDT_PROT, LP_WDT_WKEY);
        write_volatile(LP_WDT_CFG0, 0);
        write_volatile(LP_WDT_PROT, 0);
    }
}

#[inline]
fn exact_osc(t: f32, omega0: f32, zeta: f32) -> f32 {
    let wd = omega0 * libm::sqrtf(1.0 - zeta * zeta);
    libm::expf(-zeta * omega0 * t)
        * (libm::cosf(wd * t) + (zeta * omega0 / wd) * libm::sinf(wd * t))
}

#[inline]
fn exact_heat(x: f32, t: f32, alpha: f32) -> f32 {
    let pi = core::f32::consts::PI;
    libm::expf(-alpha * pi * pi * t) * libm::sinf(pi * x)
}

extern "C" {
    fn ets_get_cpu_frequency() -> u32;
    fn ets_delay_us(us: u32);
}
fn clock_check() {
    let mhz = unsafe { ets_get_cpu_frequency() };
    let start = read_mcycle64();
    unsafe { ets_delay_us(10000) };
    let ticks = read_mcycle64() - start;
    uprintln!("CLOCK rom_mhz={} ticks_10ms={}", mhz, ticks);
    assert!(mhz > 0 && ticks.abs_diff(mhz as u64 * 10000) < 2000);
}
fn snapshot(label: &str, blob: &[u8]) {
    Model::from_bytes(blob).unwrap().validate().unwrap();
    let _ = write!(Uart, "PIN1 {} ", label);
    let mut hash = 2166136261u32;
    for &b in blob {
        hash = (hash ^ b as u32).wrapping_mul(16777619);
        let _ = write!(Uart, "{:02x}", b);
    }
    uprintln!(" fnv={:08x}", hash);
}
fn progress(step: u32, cyc: u64, terms: &pinn_core::pde::PdeTerms) {
    let _ = write!(Uart, "step={} cycles={} loss=", step, cyc);
    fmt_sci(terms.total);
    let _ = write!(Uart, " data=");
    fmt_sci(terms.data_loss);
    let _ = write!(Uart, " pde=");
    fmt_sci(terms.pde_loss);
}
fn fmt_sci(v: f32) {
    if !v.is_finite() {
        let _ = write!(Uart, "nan");
        return;
    }
    if v == 0.0 {
        let _ = write!(Uart, "0.0000e+0");
        return;
    }
    let neg = v < 0.0;
    let mut a = if neg { -v } else { v };
    let mut exp: i32 = 0;
    while a >= 10.0 {
        a *= 0.1;
        exp += 1;
    }
    while a < 1.0 {
        a *= 10.0;
        exp -= 1;
    }
    let scaled = (a * 10000.0 + 0.5) as u32;
    let mut ip = scaled / 10000;
    let mut fp = scaled % 10000;
    if ip >= 10 {
        ip = 1;
        fp = 0;
        exp += 1;
    }
    let _ = write!(
        Uart,
        "{}{}.{:04}e{}{}",
        if neg { "-" } else { "" },
        ip,
        fp,
        if exp >= 0 { "+" } else { "" },
        exp
    );
}

fn fmt_fix4(v: f32) {
    let neg = v < 0.0;
    let a = if neg { -v } else { v };
    let scaled = (a * 10000.0 + 0.5) as u32;
    let _ = write!(
        Uart,
        "{}{}.{:04}",
        if neg { "-" } else { "" },
        scaled / 10000,
        scaled % 10000
    );
}

fn run_oscillator_exp(ram: &mut [u8], persistent: &mut [f32], scratch: &mut [f32]) {
    uprintln!("[EXP-A] DampedOscillator forward PINN (zero interior data)");
    let omega0 = 2.0f32;
    let zeta = 0.25f32;
    let pde = Pde::DampedOscillator { omega0, zeta };
    let shape = Shape {
        inputs: 1,
        hidden: 12,
        outputs: 1,
        layers: 2,
        activation: Activation::Tanh,
    };
    let nbytes = init_model(shape, 7, ram).unwrap();
    let blob = &mut ram[..nbytes];

    const NC: usize = 25;
    let mut xs = [0.0f32; NC + 2];
    let mut pts = [PdePoint::residual(1.0 / NC as f32); NC + 2];
    for k in 0..NC {
        xs[k] = 2.0 * (k + 1) as f32 / NC as f32;
        pts[k] = PdePoint::residual(1.0 / NC as f32);
    }
    xs[NC] = 0.0;
    pts[NC] = PdePoint::value(1.0, 10.0);
    xs[NC + 1] = 0.0;
    pts[NC + 1] = PdePoint::deriv1(0, 0.0, 4.0);

    let cfg = TrainConfig {
        trainable: Trainable::Full,
        optimizer: Optimizer::Adam,
        clip: 5.0,
    };
    let sz = Model::from_bytes(blob).unwrap().train_size(cfg).unwrap();
    persistent[..sz.persistent].fill(0.0);
    uprintln!(
        "  model={}B params={} pers={}f32 scratch={}f32",
        nbytes,
        sz.parameters,
        sz.persistent,
        sz.scratch
    );

    snapshot("init", blob);
    let mut dt_cyc = 0u64;
    uprintln!("BEGIN steps=2500");
    for step in 0..2500u32 {
        let tick = read_mcycle64();
        let lr = if step < 1200 { 0.01 } else { 0.003 };
        let terms = pinn_train_pde(
            blob,
            pde,
            &xs,
            &pts,
            cfg,
            lr,
            &mut persistent[..sz.persistent],
            &mut scratch[..sz.scratch],
        )
        .unwrap();
        dt_cyc += read_mcycle64() - tick;
        if step <= 2 || step == 10 || step % 100 == 0 || step == 2499 {
            progress(step, dt_cyc, &terms);
            uprintln!("");
        }
    }
    uprintln!("END steps=2500 cycles={}", dt_cyc);
    snapshot("final", blob);
    let m = Model::from_bytes(blob).unwrap();
    let mut work = [0.0f32; 32];
    let mut mse = 0.0f32;
    let mut max_err = 0.0f32;
    for k in 0..51 {
        let t = 2.0 * k as f32 / 50.0;
        let pred = m.forward(&[t], &mut work).unwrap()[0];
        let err = libm::fabsf(pred - exact_osc(t, omega0, zeta));
        mse += err * err;
        if err > max_err {
            max_err = err;
        }
    }
    let rmse = libm::sqrtf(mse / 51.0);
    let _ = write!(Uart, "DONE RMSE=");
    fmt_sci(rmse);
    let _ = write!(Uart, " max=");
    fmt_sci(max_err);
    uprintln!("");

    // Benchmark 1000 forward and 1000 forward_jet evaluations.
    let mut sink = 0.0f32;
    let t1 = read_mcycle64();
    for k in 0..1000u32 {
        let t = (k as f32) * 0.002;
        sink += m.forward(&[t], &mut work).unwrap()[0];
    }
    let fwd_cyc = read_mcycle64() - t1;

    let mut jet_work = [0.0f32; 96];
    let (mut u, mut du, mut ddu) = ([0.0f32; 1], [0.0f32; 1], [0.0f32; 1]);
    let t2 = read_mcycle64();
    for k in 0..1000u32 {
        let t = (k as f32) * 0.002;
        m.forward_jet(&[t], 0, &mut jet_work, &mut u, &mut du, &mut ddu)
            .unwrap();
        sink += u[0] + du[0] + ddu[0];
    }
    let jet_cyc = read_mcycle64() - t2;
    let _ = write!(
        Uart,
        "  LATENCY fwd={} cyc/call | jet(u,du,ddu)={} cyc/call (chk=",
        fwd_cyc / 1000,
        jet_cyc / 1000
    );
    fmt_fix4(sink * 1e-3);
    uprintln!(")");
}

fn run_heat1d_exp(ram: &mut [u8], persistent: &mut [f32], scratch: &mut [f32]) {
    uprintln!("[EXP-B] Heat1d 2D PDE forward PINN (zero interior data)");
    let alpha = 0.1f32;
    let pde = Pde::Heat1d { alpha };
    let shape = Shape {
        inputs: 2,
        hidden: 12,
        outputs: 1,
        layers: 2,
        activation: Activation::Tanh,
    };
    let nbytes = init_model(shape, 19, ram).unwrap();
    let blob = &mut ram[..nbytes];

    // 25 interior + 9 IC + 12 BC = 46 points
    let mut xs = [0.0f32; 92];
    let mut pts = [PdePoint::residual(0.0); 46];
    let mut idx = 0usize;
    for ix in 1..=5 {
        for it in 1..=5 {
            xs[2 * idx] = ix as f32 / 6.0;
            xs[2 * idx + 1] = 0.5 * it as f32 / 5.0;
            pts[idx] = PdePoint::residual(1.0 / 25.0);
            idx += 1;
        }
    }
    for ix in 0..=8 {
        let x = ix as f32 / 8.0;
        xs[2 * idx] = x;
        xs[2 * idx + 1] = 0.0;
        pts[idx] = PdePoint::value(libm::sinf(core::f32::consts::PI * x), 2.0 / 9.0);
        idx += 1;
    }
    for it in 1..=6 {
        let t = 0.5 * it as f32 / 6.0;
        xs[2 * idx] = 0.0;
        xs[2 * idx + 1] = t;
        pts[idx] = PdePoint::value(0.0, 2.0 / 12.0);
        idx += 1;
        xs[2 * idx] = 1.0;
        xs[2 * idx + 1] = t;
        pts[idx] = PdePoint::value(0.0, 2.0 / 12.0);
        idx += 1;
    }

    let cfg = TrainConfig {
        trainable: Trainable::Full,
        optimizer: Optimizer::Adam,
        clip: 5.0,
    };
    let sz = Model::from_bytes(blob).unwrap().train_size(cfg).unwrap();
    persistent[..sz.persistent].fill(0.0);
    uprintln!(
        "  model={}B params={} pers={}f32 scratch={}f32 pts={}",
        nbytes,
        sz.parameters,
        sz.persistent,
        sz.scratch,
        idx
    );

    snapshot("init", blob);
    let mut dt_cyc = 0u64;
    uprintln!("BEGIN steps=2000");
    for step in 0..2000u32 {
        let tick = read_mcycle64();
        let lr = if step < 1000 { 0.015 } else { 0.004 };
        let terms = pinn_train_pde(
            blob,
            pde,
            &xs,
            &pts,
            cfg,
            lr,
            &mut persistent[..sz.persistent],
            &mut scratch[..sz.scratch],
        )
        .unwrap();
        dt_cyc += read_mcycle64() - tick;
        if step <= 2 || step == 10 || step % 100 == 0 || step == 1999 {
            progress(step, dt_cyc, &terms);
            uprintln!("");
        }
    }
    uprintln!("END steps=2000 cycles={}", dt_cyc);
    snapshot("final", blob);
    let m = Model::from_bytes(blob).unwrap();
    let mut work = [0.0f32; 32];
    let mut mse = 0.0f32;
    let mut max_err = 0.0f32;
    for ix in 0..=10 {
        for it in 0..=10 {
            let x = ix as f32 / 10.0;
            let t = 0.5 * it as f32 / 10.0;
            let pred = m.forward(&[x, t], &mut work).unwrap()[0];
            let err = libm::fabsf(pred - exact_heat(x, t, alpha));
            mse += err * err;
            if err > max_err {
                max_err = err;
            }
        }
    }
    let rmse = libm::sqrtf(mse / 121.0);
    let _ = write!(Uart, "DONE RMSE=");
    fmt_sci(rmse);
    let _ = write!(Uart, " max=");
    fmt_sci(max_err);
    uprintln!("");
}

fn run_inverse_exp(ram: &mut [u8], persistent: &mut [f32], scratch: &mut [f32]) {
    uprintln!("[EXP-C] Inverse DampedOscillator parameter discovery on S31");
    let true_omega0 = 2.0f32;
    let true_zeta = 0.30f32;
    let mut omega0 = 1.20f32;
    let mut zeta = 0.60f32;

    let shape = Shape {
        inputs: 1,
        hidden: 12,
        outputs: 1,
        layers: 2,
        activation: Activation::Tanh,
    };
    let nbytes = init_model(shape, 11, ram).unwrap();
    let blob = &mut ram[..nbytes];

    let mut xs = [0.0f32; 33];
    let mut pts = [PdePoint::residual(0.0); 33];
    for k in 0..=12 {
        let t = 2.0 * k as f32 / 12.0;
        xs[k] = t;
        pts[k] = PdePoint::value(exact_osc(t, true_omega0, true_zeta), 10.0 / 13.0);
    }
    for k in 1..=20 {
        xs[12 + k] = 2.0 * k as f32 / 20.0;
        pts[12 + k] = PdePoint::residual(0.5 / 20.0);
    }

    let cfg = TrainConfig {
        trainable: Trainable::Full,
        optimizer: Optimizer::Adam,
        clip: 5.0,
    };
    let sz = Model::from_bytes(blob).unwrap().train_size(cfg).unwrap();
    persistent[..sz.persistent].fill(0.0);

    let (mut m0, mut v0, mut m1, mut v1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut d1, mut d2) = (0.0f32, 0.0f32);
    snapshot("init", blob);
    let mut dt_cyc = 0u64;
    uprintln!("BEGIN steps=3000");
    for step in 0..3000u32 {
        let tick = read_mcycle64();
        let pde = Pde::DampedOscillator { omega0, zeta };
        let terms = pinn_train_pde(
            blob,
            pde,
            &xs,
            &pts,
            cfg,
            0.008,
            &mut persistent[..sz.persistent],
            &mut scratch[..sz.scratch],
        )
        .unwrap();
        if step >= 400 {
            d1 = 0.9 * d1 + 0.1;
            d2 = 0.999 * d2 + 0.001;
            m0 = 0.9 * m0 + 0.1 * terms.grad_p0;
            v0 = 0.999 * v0 + 0.001 * terms.grad_p0 * terms.grad_p0;
            m1 = 0.9 * m1 + 0.1 * terms.grad_p1;
            v1 = 0.999 * v1 + 0.001 * terms.grad_p1 * terms.grad_p1;
            omega0 = (omega0 - 0.01 * (m0 / d1) / (libm::sqrtf(v0 / d2) + 1e-8)).clamp(0.1, 10.0);
            zeta = (zeta - 0.01 * (m1 / d1) / (libm::sqrtf(v1 / d2) + 1e-8)).clamp(0.0, 0.99);
        }
        dt_cyc += read_mcycle64() - tick;
        assert!(omega0.is_finite() && zeta.is_finite());
        if step <= 2 || step == 10 || step % 100 == 0 || step == 2999 {
            progress(step, dt_cyc, &terms);
            let _ = write!(Uart, " omega0=");
            fmt_fix4(omega0);
            let _ = write!(Uart, " zeta=");
            fmt_fix4(zeta);
            uprintln!("");
        }
    }
    uprintln!("END steps=3000 cycles={}", dt_cyc);
    snapshot("final", blob);
    let _ = write!(Uart, "DONE omega0=");
    fmt_fix4(omega0);
    let _ = write!(Uart, " (true 2.0000) zeta=");
    fmt_fix4(zeta);
    uprintln!(" (true 0.3000)");
}

#[no_mangle]
pub extern "C" fn rust_main() -> ! {
    disable_lp_wdt();

    let misa = read_csr_misa();
    let uart_date = unsafe { read_volatile(UART0_DATE) };
    let mstatus: u32;
    unsafe {
        asm!("csrr {}, mstatus", out(reg) mstatus, options(nostack));
    }
    let fs = (mstatus >> 13) & 3;
    let mode = env!("BENCH_TARGET");
    assert_eq!(fs != 0, FPU != 0);
    uprintln!("MODE target={} fs={}", mode, fs);
    clock_check();
    uprintln!("");
    uprintln!("=== PinnMCU ESP32-S31 BARE-METAL SRAM BENCH ===");
    uprintln!(
        "ISA={} misa=0x{:08x} F_ext={} C_ext={} hart={} uart_date=0x{:08x}",
        mode,
        misa,
        (misa >> 5) & 1,
        (misa >> 2) & 1,
        read_csr_mhartid(),
        uart_date
    );
    uprintln!(
        "mvendorid=0x{:08x} SRAM=0x2F004000..0x2F040000",
        read_csr_mvendorid()
    );

    let mut ram = [0u8; 1024];
    let mut persistent = [0.0f32; 512];
    let mut scratch = [0.0f32; 600];

    let total_t0 = read_mcycle64();
    run_oscillator_exp(&mut ram, &mut persistent, &mut scratch);
    run_heat1d_exp(&mut ram, &mut persistent, &mut scratch);
    run_inverse_exp(&mut ram, &mut persistent, &mut scratch);
    let total_cyc = read_mcycle64() - total_t0;
    clock_check();
    uprintln!("=== ALL_DONE total_cycles={} ===", total_cyc);

    loop {
        unsafe { asm!("wfi") };
    }
}
