// Compare the Versal primitive with signed arithmetic on every enabled edge,
// including bubbles and the positive extreme (three pairs of minimum operands).
`timescale 1ns/1ps
module tb_dot3;
  logic clk = 0, en;
  logic [2:0][8:0] a;
  logic [2:0][7:0] b;
  logic signed [17:0] got, expected;
  otpu_dot3 u_dut (.clk, .en, .a, .b, .p(got));
  always #5 clk = !clk;
  initial begin
    #101;
    for (int i = 0; i < 512; i++) begin
      @(negedge clk);
      en = i == 0 || i % 5 != 1;
      for (int lane = 0; lane < 3; lane++) begin
        a[lane] = (i == 0) ? 9'h100 : 9'($urandom);
        b[lane] = (i == 0) ? 8'h80 : 8'($urandom);
      end
      if (en) begin
        expected = '0;
        for (int lane = 0; lane < 3; lane++)
          expected += 18'($signed(a[lane]) * $signed(b[lane]));
      end
      @(posedge clk);
      #1;
      if (got !== expected) $fatal(1, "dot3: step %0d, got %0d expected %0d", i, got, expected);
    end
    $display("PASS signed dot3");
    $finish;
  end
endmodule
