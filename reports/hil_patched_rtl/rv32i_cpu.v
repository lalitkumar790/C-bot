// Minimal 2-stage pipelined RV32I subset core for live verification testing.
// Supports:
//   - R-type: ADD, SUB, SLL, SLT, SLTU, XOR, SRL, SRA, OR, AND
//   - I-type ALU: ADDI, SLTI, SLTIU, XORI, ORI, ANDI, SLLI, SRLI, SRAI
//   - Loads/Stores: LW, SW (word-aligned)
//   - Branches: BEQ, BNE, BLT, BGE, BLTU, BGEU
//   - Jumps: JAL, JALR
//   - Upper imm: LUI, AUIPC
//   - System: EBREAK (halts cleanly)
//
// Toggleable intentional microarchitectural bugs (for testing the agent):
//   -DBUG_SLTU_SIGNED  : SLTU/SLTIU mistakenly perform signed comparison
//   -DBUG_LOAD_USE     : LW result is NOT forwarded/stalled to the next instruction
//   -DBUG_BRANCH_FLUSH : Taken branch executes the next sequential instruction (shadow leak)

`timescale 1ns/1ps

module rv32i_cpu #(
    parameter IMEM_WORDS = 256,
    parameter DMEM_WORDS = 256
)(
    input  wire        clk,
    input  wire        rst,
    output reg         halted,
    output reg  [31:0] cycle_count,
    // Commit trace port (sampled on posedge when commit_valid == 1)
    output reg         commit_valid,
    output reg  [31:0] commit_pc,
    output reg  [31:0] commit_insn,
    output reg         commit_rd_we,
    output reg  [4:0]  commit_rd,
    output reg  [31:0] commit_rd_val
);
    reg [31:0] imem [0:IMEM_WORDS-1];
    reg [31:0] dmem [0:DMEM_WORDS-1];
    reg [31:0] regs [0:31];

    // IF stage PC
    reg [31:0] pc;

    // IF/EX pipeline register
    reg        ifex_valid;
    reg [31:0] ifex_pc;
    reg [31:0] ifex_insn;

    // Pending load bypass register (used to model load-use pipeline behavior)
    reg        prev_load_valid;
    reg [4:0]  prev_load_rd;
    reg [31:0] prev_load_val;

    integer i;

    // Decode fields from ifex_insn
    wire [6:0] opcode = ifex_insn[6:0];
    wire [4:0] rd     = ifex_insn[11:7];
    wire [2:0] funct3 = ifex_insn[14:12];
    wire [4:0] rs1    = ifex_insn[19:15];
    wire [4:0] rs2    = ifex_insn[24:20];
    wire [6:0] funct7 = ifex_insn[31:25];

    wire [31:0] imm_i = {{20{ifex_insn[31]}}, ifex_insn[31:20]};
    wire [31:0] imm_s = {{20{ifex_insn[31]}}, ifex_insn[31:25], ifex_insn[11:7]};
    wire [31:0] imm_b = {{19{ifex_insn[31]}}, ifex_insn[31], ifex_insn[7], ifex_insn[30:25], ifex_insn[11:8], 1'b0};
    wire [31:0] imm_u = {ifex_insn[31:12], 12'b0};
    wire [31:0] imm_j = {{11{ifex_insn[31]}}, ifex_insn[31], ifex_insn[19:12], ifex_insn[20], ifex_insn[30:21], 1'b0};

    // Read registers with optional load-use hazard bug
    reg [31:0] rs1_val;
    reg [31:0] rs2_val;
    always @(*) begin
        if (rs1 == 5'd0) begin
            rs1_val = 32'd0;
        end else begin
`ifdef __PATCHED_LOAD_USE__
            // Bug: reads stale regs[] without bypassing the just-completed load result
            rs1_val = regs[rs1];
`else
            rs1_val = (prev_load_valid && prev_load_rd == rs1) ? prev_load_val : regs[rs1];
`endif
        end

        if (rs2 == 5'd0) begin
            rs2_val = 32'd0;
        end else begin
`ifdef __PATCHED_LOAD_USE__
            rs2_val = regs[rs2];
`else
            rs2_val = (prev_load_valid && prev_load_rd == rs2) ? prev_load_val : regs[rs2];
`endif
        end
    end

    // Execute combinational results
    reg        ex_rd_we;
    reg [31:0] ex_rd_val;
    reg        ex_is_load;
    reg        ex_is_store;
    reg [31:0] ex_mem_addr;
    reg        ex_branch_taken;
    reg [31:0] ex_next_pc;
    reg        ex_ebreak;

    always @(*) begin
        ex_rd_we        = 1'b0;
        ex_rd_val       = 32'd0;
        ex_is_load      = 1'b0;
        ex_is_store     = 1'b0;
        ex_mem_addr     = 32'd0;
        ex_branch_taken = 1'b0;
        ex_next_pc      = ifex_pc + 32'd4;
        ex_ebreak       = 1'b0;

        case (opcode)
            7'b0110111: begin // LUI
                ex_rd_we  = 1'b1;
                ex_rd_val = imm_u;
            end
            7'b0010111: begin // AUIPC
                ex_rd_we  = 1'b1;
                ex_rd_val = ifex_pc + imm_u;
            end
            7'b1101111: begin // JAL
                ex_rd_we        = 1'b1;
                ex_rd_val       = ifex_pc + 32'd4;
                ex_branch_taken = 1'b1;
                ex_next_pc      = ifex_pc + imm_j;
            end
            7'b1100111: begin // JALR
                ex_rd_we        = 1'b1;
                ex_rd_val       = ifex_pc + 32'd4;
                ex_branch_taken = 1'b1;
                ex_next_pc      = (rs1_val + imm_i) & 32'hFFFF_FFFE;
            end
            7'b1100011: begin // Branches
                case (funct3)
                    3'b000: ex_branch_taken = (rs1_val == rs2_val);                          // BEQ
                    3'b001: ex_branch_taken = (rs1_val != rs2_val);                          // BNE
                    3'b100: ex_branch_taken = ($signed(rs1_val) < $signed(rs2_val));         // BLT
                    3'b101: ex_branch_taken = ($signed(rs1_val) >= $signed(rs2_val));        // BGE
                    3'b110: ex_branch_taken = (rs1_val < rs2_val);                           // BLTU
                    3'b111: ex_branch_taken = (rs1_val >= rs2_val);                          // BGEU
                    default: ex_branch_taken = 1'b0;
                endcase
                if (ex_branch_taken)
                    ex_next_pc = ifex_pc + imm_b;
            end
            7'b0000011: begin // LW
                if (funct3 == 3'b010) begin
                    ex_is_load  = 1'b1;
                    ex_mem_addr = rs1_val + imm_i;
                    ex_rd_we    = 1'b1;
                    ex_rd_val   = dmem[ex_mem_addr[9:2]];
                end
            end
            7'b0100011: begin // SW
                if (funct3 == 3'b010) begin
                    ex_is_store = 1'b1;
                    ex_mem_addr = rs1_val + imm_s;
                end
            end
            7'b0010011: begin // OP-IMM
                ex_rd_we = 1'b1;
                case (funct3)
                    3'b000: ex_rd_val = rs1_val + imm_i;                                     // ADDI
                    3'b010: ex_rd_val = ($signed(rs1_val) < $signed(imm_i)) ? 32'd1 : 32'd0; // SLTI
                    3'b011: begin                                                            // SLTIU
`ifdef BUG_SLTU_SIGNED
                        ex_rd_val = (rs1_val < imm_i) ? 32'd1 : 32'd0;
`else
                        ex_rd_val = (rs1_val < imm_i) ? 32'd1 : 32'd0;
`endif
                    end
                    3'b100: ex_rd_val = rs1_val ^ imm_i;                                     // XORI
                    3'b110: ex_rd_val = rs1_val | imm_i;                                     // ORI
                    3'b111: ex_rd_val = rs1_val & imm_i;                                     // ANDI
                    3'b001: ex_rd_val = rs1_val << imm_i[4:0];                               // SLLI
                    3'b101: begin
`ifdef __PATCHED_SRA_TERNARY__
                        ex_rd_val = funct7[5] ? ($signed(rs1_val) >>> imm_i[4:0]) : (rs1_val >> imm_i[4:0]);
`else
                        if (funct7[5])
                            ex_rd_val = $signed(rs1_val) >>> imm_i[4:0];                     // SRAI
                        else
                            ex_rd_val = rs1_val >> imm_i[4:0];                               // SRLI
`endif
                    end
                endcase
            end
            7'b0110011: begin // OP
                ex_rd_we = 1'b1;
                case (funct3)
                    3'b000: ex_rd_val = funct7[5] ? (rs1_val - rs2_val) : (rs1_val + rs2_val); // SUB / ADD
                    3'b001: ex_rd_val = rs1_val << rs2_val[4:0];                               // SLL
                    3'b010: ex_rd_val = ($signed(rs1_val) < $signed(rs2_val)) ? 32'd1 : 32'd0; // SLT
                    3'b011: begin                                                              // SLTU
`ifdef BUG_SLTU_SIGNED
                        ex_rd_val = (rs1_val < rs2_val) ? 32'd1 : 32'd0;
`else
                        ex_rd_val = (rs1_val < rs2_val) ? 32'd1 : 32'd0;
`endif
                    end
                    3'b100: ex_rd_val = rs1_val ^ rs2_val;                                     // XOR
                    3'b101: begin
`ifdef __PATCHED_SRA_TERNARY__
                        ex_rd_val = funct7[5] ? ($signed(rs1_val) >>> rs2_val[4:0]) : (rs1_val >> rs2_val[4:0]);
`else
                        if (funct7[5])
                            ex_rd_val = $signed(rs1_val) >>> rs2_val[4:0];                     // SRA
                        else
                            ex_rd_val = rs1_val >> rs2_val[4:0];                               // SRL
`endif
                    end
                    3'b110: ex_rd_val = rs1_val | rs2_val;                                     // OR
                    3'b111: ex_rd_val = rs1_val & rs2_val;                                     // AND
                endcase
            end
            7'b1110011: begin // SYSTEM (EBREAK = 0x00100073)
                if (ifex_insn == 32'h00100073)
                    ex_ebreak = 1'b1;
            end
            default: begin end
        endcase
    end

    // Sequential state update
    always @(posedge clk) begin
        if (rst) begin
            pc              <= 32'd0;
            ifex_valid      <= 1'b0;
            ifex_pc         <= 32'd0;
            ifex_insn       <= 32'h0000_0013; // NOP
            prev_load_valid <= 1'b0;
            prev_load_rd    <= 5'd0;
            prev_load_val   <= 32'd0;
            halted          <= 1'b0;
            cycle_count     <= 32'd0;
            commit_valid    <= 1'b0;
            commit_pc       <= 32'd0;
            commit_insn     <= 32'd0;
            commit_rd_we    <= 1'b0;
            commit_rd       <= 5'd0;
            commit_rd_val   <= 32'd0;
            for (i = 0; i < 32; i = i + 1)
                regs[i] <= 32'd0;
            for (i = 0; i < DMEM_WORDS; i = i + 1)
                dmem[i] <= 32'd0;
        end else if (!halted) begin
            cycle_count  <= cycle_count + 32'd1;
            commit_valid <= 1'b0;

            // Complete EX stage
            if (ifex_valid) begin
                commit_valid  <= 1'b1;
                commit_pc     <= ifex_pc;
                commit_insn   <= ifex_insn;
                commit_rd_we  <= (ex_rd_we && rd != 5'd0);
                commit_rd     <= rd;
                commit_rd_val <= (rd != 5'd0) ? ex_rd_val : 32'd0;

                if (ex_ebreak) begin
                    halted <= 1'b1;
                end else begin
                    if (ex_is_store) begin
                        dmem[ex_mem_addr[9:2]] <= rs2_val;
                    end

                    // Commit register write
                    // For BUG_LOAD_USE, delay writing loaded value into regs[] by one cycle
                    // (while clean mode forwards prev_load_val immediately via bypass mux).
`ifdef __PATCHED_LOAD_USE__
                    if (prev_load_valid && prev_load_rd != 5'd0)
                        regs[prev_load_rd] <= prev_load_val;
                    if (ex_rd_we && rd != 5'd0 && !ex_is_load)
                        regs[rd] <= ex_rd_val;
`else
                    if (ex_rd_we && rd != 5'd0)
                        regs[rd] <= ex_rd_val;
`endif
                    prev_load_valid <= (ex_is_load && rd != 5'd0);
                    prev_load_rd    <= rd;
                    prev_load_val   <= ex_rd_val;
                end
            end else begin
                prev_load_valid <= 1'b0;
            end

            // Update IF/EX pipeline register and PC
            if (ifex_valid && ex_ebreak) begin
                ifex_valid <= 1'b0;
            end else if (ifex_valid && ex_branch_taken) begin
`ifdef __PATCHED_BRANCH_FLUSH__
                // Bug: fails to flush the already-fetched sequential instruction!
                ifex_valid <= 1'b1;
                ifex_pc    <= pc;
                ifex_insn  <= imem[pc[9:2]];
                pc         <= ex_next_pc;
`else
                // Clean: flush wrong-path instruction, redirect PC
                ifex_valid <= 1'b0;
                pc         <= ex_next_pc;
`endif
            end else begin
                ifex_valid <= 1'b1;
                ifex_pc    <= pc;
                ifex_insn  <= imem[pc[9:2]];
                pc         <= pc + 32'd4;
            end
        end else begin
            commit_valid <= 1'b0;
        end
    end
endmodule
