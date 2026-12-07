// Compare the native cell against the same two FP32 operations used by the ISA.
`timescale 1ns/1ps
module tb_fp_mac;
  import otpu_fp::*;
  logic clk = 0, en;
  f32_t a, b, c, p, refp [6];
  logic [5:0] valid = '0;
  otpu_fp_mac u_dut (.clk, .en, .a, .b, .c, .p);
  always #5 clk = !clk;
  initial begin
    #101;
    for (int i = 0; i < 512; i++) begin
      @(negedge clk);
      en = i % 7 != 3;
      a = $urandom; b = $urandom; c = $urandom;
      case (i % 16)
        0: begin a = 32'h40000000; b = 32'h40400000; c = 32'h40800000; end
        1: begin a = 32'h7f800000; b = 32'h00000000; end
        2: begin a = 32'h80000000; c = 32'h80000000; end
        3: begin a = 32'h00000001; c = 32'h00800000; end
        4: begin a = 32'h3f800001; b = 32'h3f7ffffe; c = 32'hbf800000; end
        5: begin a = 32'h00800000; b = 32'h3f000000; c = 32'h00000001; end
        6: begin a = 32'h7f7fffff; b = 32'h40000000; c = 32'hff800000; end
        default: ;
      endcase
      if (en) begin
        for (int j = 5; j > 0; j--) refp[j] = refp[j-1];
        refp[0] = fp_add(fp_mul(a, b), c);
        valid = {valid[4:0], 1'b1};
      end
      @(posedge clk);
      #1;
      if (valid[5] && refp[5] !== p)
        $fatal(1, "fp_mac step %0d got %h expected %h", i, p, refp[5]);
    end
    $display("PASS fp_mac");
    $finish;
  end
endmodule
