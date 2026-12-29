`timescale 1ns/1ps

module tb_rv32i;
    reg clk = 0;
    reg rst = 1;

    wire        halted;
    wire [31:0] cycle_count;
    wire        commit_valid;
    wire [31:0] commit_pc;
    wire [31:0] commit_insn;
    wire        commit_rd_we;
    wire [4:0]  commit_rd;
    wire [31:0] commit_rd_val;

    rv32i_cpu dut (
        .clk(clk),
        .rst(rst),
        .halted(halted),
        .cycle_count(cycle_count),
        .commit_valid(commit_valid),
        .commit_pc(commit_pc),
        .commit_insn(commit_insn),
        .commit_rd_we(commit_rd_we),
        .commit_rd(commit_rd),
        .commit_rd_val(commit_rd_val)
    );

    always #5 clk = ~clk;

    reg [1023:0] hex_path;
    integer max_cycles;
    integer i;

    initial begin
        max_cycles = 200;
        if (!$value$plusargs("HEX=%s", hex_path)) begin
            $display("{\"error\":\"missing +HEX=<path>\"}");
            $finish;
        end
        if ($value$plusargs("MAX_CYCLES=%d", max_cycles)) begin end

        for (i = 0; i < 256; i = i + 1)
            dut.imem[i] = 32'h0010_0073; // Default EBREAK guard

        $readmemh(hex_path, dut.imem);

        // Reset for 2 cycles
        rst = 1;
        repeat (2) @(posedge clk);
        rst = 0;

        // Run until halt or timeout
        while (!halted && cycle_count < max_cycles) begin
            @(posedge clk);
            #1;
            if (commit_valid) begin
                $display("{\"type\":\"commit\",\"pc\":%0d,\"insn\":\"0x%08x\",\"rd_we\":%0d,\"rd\":%0d,\"val\":\"0x%08x\"}",
                         commit_pc, commit_insn, commit_rd_we, commit_rd, commit_rd_val);
            end
        end

        $display("{\"type\":\"end\",\"halted\":%0d,\"cycles\":%0d}", halted, cycle_count);
        $finish;
    end
endmodule
