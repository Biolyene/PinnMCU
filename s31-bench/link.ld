ENTRY(_start)

MEMORY
{
    SRAM (rwx) : ORIGIN = 0x2F004000, LENGTH = 240K
}

SECTIONS
{
    .text 0x2F004000 : {
        KEEP(*(.init))
        *(.text .text.*)
    } > SRAM

    .rodata : ALIGN(4) {
        *(.rodata .rodata.*)
        *(.srodata .srodata.*)
    } > SRAM

    .data : ALIGN(4) {
        *(.data .data.*)
        *(.sdata .sdata.*)
    } > SRAM

    .bss (NOLOAD) : ALIGN(4) {
        __bss_start = .;
        *(.bss .bss.*)
        *(.sbss .sbss.*)
        *(COMMON)
        . = ALIGN(4);
        __bss_end = .;
    } > SRAM

    __stack_top = ORIGIN(SRAM) + LENGTH(SRAM);
    ASSERT(__bss_end + 32768 <= __stack_top, "insufficient stack")
    ASSERT(_start == ORIGIN(SRAM), "bad entry")
}

ets_get_cpu_frequency = 0x2f800040;
ets_delay_us = 0x2f80003c;
