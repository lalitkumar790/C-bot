// Real open-source YosysHQ/picorv32 testbench using native RISCV_FORMAL (RVFI) commit trace.
`timescale 1ns/1ps

module tb_picorv32;
    reg clk = 0;
    reg resetn = 0;
    always #5 clk = ~clk;

    wire        trap;
    wire        mem_valid;
    wire        mem_instr;
    reg         mem_ready;
    wire [31:0] mem_addr;
    wire [31:0] mem_wdata;
    wire [3:0]  mem_wstrb;
    reg  [31:0] mem_rdata;

    wire        rvfi_valid;
    wire [63:0] rvfi_order;
    wire [31:0] rvfi_insn;
    wire        rvfi_trap;
    wire        rvfi_halt;
    wire [4:0]  rvfi_rd_addr;
    wire [31:0] rvfi_rd_wdata;
    wire [31:0] rvfi_pc_rdata;
    wire [31:0] rvfi_pc_wdata;

    reg [31:0] imem [0:255];
    reg [31:0] dmem [0:255];

    picorv32 #(
        .ENABLE_COUNTERS(0),
        .ENABLE_COUNTERS64(0),
        .REGS_INIT_ZERO(1),
        .ENABLE_MUL(1),
        .ENABLE_DIV(1),
        .CATCH_MISALIGN(1),
        .CATCH_ILLINSN(1),
        .COMPRESSED_ISA(0),
        .PROGADDR_RESET(32'h0000_0000)
    ) dut (
        .clk(clk),
        .resetn(resetn),
        .trap(trap),
        .mem_valid(mem_valid),
        .mem_instr(mem_instr),
        .mem_ready(mem_ready),
        .mem_addr(mem_addr),
        .mem_wdata(mem_wdata),
        .mem_wstrb(mem_wstrb),
        .mem_rdata(mem_rdata),
        .pcpi_wr(1'b0),
        .pcpi_rd(32'd0),
        .pcpi_wait(1'b0),
        .pcpi_ready(1'b0),
        .irq(32'd0),
        .rvfi_valid(rvfi_valid),
        .rvfi_order(rvfi_order),
        .rvfi_insn(rvfi_insn),
        .rvfi_trap(rvfi_trap),
        .rvfi_halt(rvfi_halt),
        .rvfi_rd_addr(rvfi_rd_addr),
        .rvfi_rd_wdata(rvfi_rd_wdata),
        .rvfi_pc_rdata(rvfi_pc_rdata),
        .rvfi_pc_wdata(rvfi_pc_wdata)
    );

    // Deterministic LFSR for reproducible random mem_ready backpressure stalls
    integer stall_pct;
    integer stall_seed;
    reg [31:0] lfsr;
    wire allow_ready = (stall_pct <= 0) || ((lfsr % 100) >= stall_pct);

    // Harvard split memory with configurable random mem_ready stalls
    always @(posedge clk) begin
        if (!resetn) begin
            mem_ready <= 1'b0;
            lfsr <= (stall_seed == 0) ? 32'hACE1_1234 : stall_seed;
        end else begin
            lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            mem_ready <= 1'b0;
            if (mem_valid && !mem_ready && allow_ready) begin
                mem_ready <= 1'b1;
                if (mem_instr) begin
                    mem_rdata <= imem[mem_addr[9:2]];
                end else begin
                    if (|mem_wstrb) begin
                        if (mem_wstrb[0]) dmem[mem_addr[9:2]][7:0]   <= mem_wdata[7:0];
                        if (mem_wstrb[1]) dmem[mem_addr[9:2]][15:8]  <= mem_wdata[15:8];
                        if (mem_wstrb[2]) dmem[mem_addr[9:2]][23:16] <= mem_wdata[23:16];
                        if (mem_wstrb[3]) dmem[mem_addr[9:2]][31:24] <= mem_wdata[31:24];
                    end
                    mem_rdata <= dmem[mem_addr[9:2]];
                end
            end
        end
    end

    reg [1023:0] hex_path;
    integer max_cycles;
    integer cycles;
    integer i;
    reg done;

    initial begin
        max_cycles = 4000;
        cycles = 0;
        done = 0;
        stall_pct = 0;
        stall_seed = 32'hACE1_1234;

        if (!$value$plusargs("HEX=%s", hex_path)) begin
            $display("{\"error\":\"missing +HEX=<path>\"}");
            $finish;
        end
        if ($value$plusargs("MAX_CYCLES=%d", max_cycles)) begin end
        if ($value$plusargs("STALL_PCT=%d", stall_pct)) begin end
        if ($value$plusargs("SEED=%d", stall_seed)) begin end

        for (i = 0; i < 256; i = i + 1) begin
            imem[i] = 32'h0010_0073; // EBREAK guard
            dmem[i] = 32'd0;
        end
        $readmemh(hex_path, imem);

        resetn = 0;
        repeat (5) @(posedge clk);
        resetn = 1;

        while (!done && cycles < max_cycles) begin
            @(posedge clk);
            cycles = cycles + 1;
            if (rvfi_valid) begin
                $display("{\"type\":\"commit\",\"pc\":%0d,\"insn\":\"0x%08x\",\"rd_we\":%0d,\"rd\":%0d,\"val\":\"0x%08x\"}",
                         rvfi_pc_rdata, rvfi_insn, (rvfi_rd_addr != 5'd0), rvfi_rd_addr, rvfi_rd_wdata);
                if (rvfi_insn == 32'h0010_0073 || rvfi_halt || rvfi_trap)
                    done = 1;
            end else if (trap && !done) begin
                $display("{\"type\":\"commit\",\"pc\":%0d,\"insn\":\"0x00100073\",\"rd_we\":0,\"rd\":0,\"val\":\"0x00000000\"}",
                         rvfi_pc_wdata);
                done = 1;
            end
        end

        $display("{\"type\":\"end\",\"halted\":%0d,\"cycles\":%0d}", done, cycles);
        $finish;
    end
endmodule
