// Floating MXU. One FP32 MAC per stationary column, one streamed element a cycle. Six
// independent sums cover the cell latency. A completed row reduces them in slot order,
// then applies Sa, Sw and the optional old output. All arithmetic uses the tech MAC.
module otpu_mxf
  import otpu_pkg::*;
  import otpu_fp::*;
#(
  parameter int D = 128, MCOLS = 8, WG = 8, AW = 36, ASK = 16,
  parameter bit CHASH = 1'b1,
  parameter int WA = waw(AW)
) (
  input  logic                   clk, rst, start,
  input  cmd_t                   cmd,
  output logic                   done,
  output logic [15:0]            act_blk,
  output logic [7:0]             act_grp,
  output logic [MCOLS-1:0]       act_ren,
  input  logic [MCOLS*D*8-1:0]   act_low, act_high,
  input  logic [MCOLS*64-1:0]    act_scale,
  output logic                   b_req,
  input  logic                   b_gnt, b_rvalid,
  output logic [WA-1:0]          b_addr,
  input  logic [D*8-1:0]         b_rdata,
  output logic                   t_re, t_we,
  output logic [31:0]            t_addr, t_data,
  input  logic                   t_take, t_lost, t_gnt,
  input  logic [31:0]            t_q
);
  localparam int DL = $clog2(D), LG = (WG > 1) ? $clog2(WG) : 0;
  localparam int CW = MCOLS > 1 ? $clog2(MCOLS) : 1;
  localparam int LAT = 6;
  typedef enum logic [4:0] {IDLE, ROW_START, PLAN, ADDRESS, REQUEST, RECEIVE, ACT_WAIT,
                            TERMS, DRAIN, REDUCE, SCALE_A, SCALE_W, ACCUM, MAC_WAIT,
                            READ_OLD, READ_ALPHA, READ_WAIT, READ_DATA, WRITE, MAX_WRITE} state_t;
  state_t state, op;
  typedef enum logic [1:0] {SW, META, WEIGHT0, WEIGHT1} fetch_t;
  fetch_t fetch;
  cmd_t c;
  wire [2:0] wf = c.flags[6:4];
  wire four = wf inside {3'd1, 3'd2, 3'd3};
  wire wide = wf == 3'd4 || wf == 3'd5;
  wire grouped = c.lg != 0;
  wire kt = grouped && c.w5[0];
  wire unit = c.flags[0], acc = c.flags[1], rmax = c.flags[2], ascale = c.flags[3];
  logic [15:0] n;
  logic [7:0] k, r0;
  logic [DL-1:0] i;
  logic [CW-1:0] j;
  wire [7:0] kb = c.w4[23:16], m = c.w6[23:16];
  wire tail = kt && k == kb - 1'b1;
  wire [15:0] group_n = n >> c.lg;
  wire odd = kt && group_n[0];
  wire [15:0] row_n = n & ((16'd1 << c.lg) - 1'b1);
  wire [15:0] lane = four && grouped ? row_n >> 1 : row_n;
  wire last_j = int'(j) + 1 == MCOLS || int'(r0) + int'(j) + 1 >= int'(m);
  wire last_n = n + 16'd1 == c.w4[15:0];
  wire [31:0] stride = 32'(c.w6[15:0]);
  logic [31:0] row_off, max_off, row0, max0, alpha0, old_addr;
  // Prepare the first addresses while the MAC runs. TMEM takes a registered address
  // on every read/write cycle, including consecutive granted lanes of an epilogue.
  always_ff @(posedge clk) begin
    row_off <= 32'(r0) * stride;
    max_off <= 32'(m) * stride;
    row0 <= c.w3 + row_off + 32'(n);
    max0 <= c.w3 + max_off + 32'(r0);
    alpha0 <= c.w2 + 32'(r0);
  end
  logic [AW-1:0] data_base, scale_base, sw_addr, meta_addr, chunk, addr;
  logic [AW-1:0] waddr0, waddr1;
  logic [DL-1:0] offset;
  logic [D*8-1:0] w0, w1;
  logic [63:0] meta;
  f32_t sw;
  logic [7:0] wait_n;
  wire [AW-1:0] step = AW'(D) << (grouped ? LG : 0);
  function automatic logic [AW-1:0] lane_addr(input logic [AW-1:0] base, input logic [15:0] ln);
    logic [AW-1:0] h;
    h = '0;
    if (CHASH && WG > 1 && grouped)
      for (int b = DL + LG; b < AW; b++) h[(b-DL-LG) % ((LG == 0) ? 1 : LG)] ^= base[b];
    return base + ((AW'(ln) ^ h) << DL);
  endfunction
  assign b_req = state == REQUEST;
  assign b_addr = WA'((addr & ~AW'(D-1)) >> 2);
  assign act_blk = 16'(c.w6[31:24]) + 16'(k);
  assign act_grp = 8'(int'(r0) / MCOLS);
  for (genvar col = 0; col < MCOLS; col++)
    assign act_ren[col] = state == PLAN && int'(r0) + col < int'(m);

  // Decode the stored integer factor v * 2^-d exactly into binary32, with openTPU FTZ.
  function automatic f32_t int_scale(input logic signed [15:0] v, input logic [7:0] d);
    logic [15:0] mag, norm;
    logic [3:0] top;
    logic [7:0] e;
    mag = v[15] ? -v : v;
    top = '0;
    for (int b = 0; b < 16; b++)
      if (mag[b]) top = 4'(b);
    norm = mag << (4'd15 - top);
    e = 8'd127 + 8'(top);
    return (mag == 0 || e <= d) ? {v[15], 31'd0} : {v[15], (e - d), norm[14:0], 8'd0};
  endfunction
  function automatic logic signed [7:0] dec4(input logic [3:0] x, input bit e2m1);
    logic signed [7:0] mag;
    if (!e2m1) return 8'($signed(x));
    case (x[2:0])
      3'd5: mag = 6;
      3'd6: mag = 8;
      3'd7: mag = 12;
      default: mag = 8'(x[2:0]);
    endcase
    return x[3] ? -mag : mag;
  endfunction
  logic [15:0] code;
  logic [7:0] dw, nv;
  logic [5:0] mult;
  logic [DL-1:0] ix;
  always_comb begin
    ix = i;
    if (wide) ix = i << 1;
    else if (four && !grouped) ix = {k[0], i[DL-1:1]};
    if (tail) ix[DL-1] = odd;
    code = 16'(w0 >> (8*int'(ix)));
    if (wide && i[DL-1]) code = 16'(w1 >> (8*int'(ix)));
    dw = meta[7:0];
    mult = four ? meta[8 + 6*int'(i[DL-1 -: 2]) +: 6] : 6'd1;
    nv = meta[8*int'(i[DL-1 -: 3]) +: 8];
    if (wf == 3'd3) begin
      dw = 8'd15 - ((nv[6:3] == 0) ? 8'd1 : 8'(nv[6:3]));
      mult = {2'd0, |nv[6:3], nv[2:0]};
    end
    if (unit || c.flags[7]) begin dw = '0; mult = 6'd1; end
  end

  // Three input stages: select a byte pair from the weight beat, decode its code and
  // block multiplier, then normalize a signed integer coefficient into binary32.
  logic [15:0] code1;
  logic [2:0] wf1;
  logic hi1, four1, zero1, zero2, float2;
  logic [7:0] dw1, dw2;
  logic [5:0] mult1;
  logic signed [7:0] wc1;
  logic signed [15:0] coeff2;
  f32_t fweight2, weight_r;
  always_comb
    wc1 = four1 ? dec4(hi1 ? code1[7:4] : code1[3:0], wf1 != 3'd1) : $signed(code1[7:0]);
  always_ff @(posedge clk) begin
    code1 <= code; wf1 <= wf; four1 <= four; hi1 <= grouped ? n[0] : i[0];
    dw1 <= dw; mult1 <= mult; zero1 <= tail && i[DL-1];
    coeff2 <= 16'(wc1) * $signed({1'b0, mult1});
    fweight2 <= act_unpack(code1, 4'(wf1) - 4'd3);
    dw2 <= dw1; float2 <= wf1[2]; zero2 <= zero1;
    weight_r <= zero2 ? F_ZERO : float2 ? fweight2 : int_scale(coeff2, dw2);
  end

  logic [2:0] phase, phase1, phase2, term_slot, ri, delay_n;
  logic [1:0] decode_v;
  logic term_v, read_alpha;
  logic [LAT-1:0] pv;
  logic [2:0] slot [LAT];
  f32_t sa [MCOLS], sum [MCOLS], old [MCOLS], alpha [MCOLS], mx [MCOLS], p [MCOLS];
  f32_t part [MCOLS][LAT];
  always_ff @(posedge clk) begin
    decode_v <= rst ? '0 : {decode_v[0], state == TERMS};
    term_v <= !rst && decode_v[1];
    phase1 <= phase; phase2 <= phase1; term_slot <= phase2;
    pv <= rst ? '0 : {pv[LAT-2:0], term_v};
    slot[0] <= term_slot;
    for (int l = 1; l < LAT; l++) slot[l] <= slot[l-1];
  end
  for (genvar col = 0; col < MCOLS; col++) begin : g_col
    wire [63:0] rec = act_scale[64*col +: 64];
    wire [3:0] fmt = (rec[63:36] == ACT_MARK[31:4]) ? rec[35:32] : AF_INT;
    wire [15:0] raw = {act_high[8*(col*D + int'(i)) +: 8], act_low[8*(col*D + int'(i)) +: 8]};
    logic [15:0] raw1;
    logic [7:0] da1;
    logic [3:0] fmt1;
    f32_t ar2, ar, a, b, cv;
    always_ff @(posedge clk) begin
      raw1 <= raw; fmt1 <= fmt; da1 <= rec[32 + 8*int'(i[DL-1 -: 2]) +: 8];
      ar2 <= fmt1 == AF_INT ? int_scale(16'($signed(raw1[7:0])), da1) : act_unpack(raw1, fmt1);
      ar <= ar2;
      if (state == ACT_WAIT && k == 0) sa[col] <= rec[31:0];
      if (state == ROW_START)
        for (int l = 0; l < LAT; l++) part[col][l] <= F_ZERO;
      else if (pv[LAT-1]) part[col][slot[LAT-1]] <= p[col];
    end
    always_comb begin
      a = ar; b = weight_r;
      cv = pv[LAT-1] && slot[LAT-1] == term_slot ? p[col] : part[col][term_slot];
      case (state)
        REDUCE: begin a = F_ONE; b = part[col][ri]; cv = sum[col]; end
        // Adding -0 to a product preserves the sign of a product flushed to zero.
        SCALE_A: begin a = sum[col]; b = sa[col]; cv = 32'h80000000; end
        SCALE_W: begin a = sum[col]; b = sw; cv = 32'h80000000; end
        ACCUM: begin a = old[col]; b = ascale ? alpha[col] : F_ONE; cv = sum[col]; end
        default: ;
      endcase
    end
    otpu_fp_mac u_mac (.clk, .en(1'b1), .a, .b, .c(cv), .p(p[col]));
    always_ff @(posedge clk) begin
      if (state == DRAIN && decode_v == 0 && !term_v && pv == 0) sum[col] <= part[col][0];
      if (state == MAC_WAIT && delay_n == 0) sum[col] <= p[col];
      if (state == WRITE && t_gnt && int'(j) == col)
        mx[col] <= (n == 0) ? sum[col] : fp_max(mx[col], sum[col]);
      if (state == READ_DATA && int'(j) == col) begin
        if (read_alpha) alpha[col] <= t_q;
        else old[col] <= t_q;
      end
    end
  end
  assign t_re = state inside {READ_OLD, READ_ALPHA};
  assign t_we = state inside {WRITE, MAX_WRITE};
  assign t_data = state == MAX_WRITE ? mx[j] : sum[j];

  always_ff @(posedge clk) begin
    done <= 1'b0;
    if (rst) state <= IDLE;
    else case (state)
      IDLE: if (start) begin
        c <= cmd; r0 <= '0; n <= '0;
        state <= ROW_START;
      end
      ROW_START: begin
        k <= '0; phase <= '0;
        data_base <= AW'(cmd_a(c, 1)) + AW'(kt ? group_n >> 1 : group_n) * AW'(c.w5 & ~32'd1);
        scale_base <= AW'(cmd_a(c, 2)) + AW'(group_n) * AW'(c.w7);
        state <= PLAN;
      end
      PLAN: begin
        logic [AW-1:0] ci, entry, header;
        ci = wide ? AW'(k) << 1 : (four && !grouped) ? AW'(k >> 1) : AW'(k);
        if (odd && !tail) ci = ci + AW'(kb);
        chunk <= data_base + (ci << (DL + (grouped ? LG : 0)));
        sw_addr <= scale_base + (AW'(row_n) << 2);
        header = AW'(4) << c.lg;
        if (wf == 3'd3) header = (grouped ? AW'(8) : AW'(16)) << c.lg;
        else if (four && !grouped) header = AW'(8);
        entry = AW'(c.w4[31:24]) + (odd ? (tail ? '0 : AW'(k) + 1'b1) : AW'(k));
        entry = (entry << c.lg) + AW'(row_n);
        meta_addr <= scale_base + header + (entry << ((wf == 3'd3) ? 3 : four ? 2 : 0));
        fetch <= (!unit && k == 0) ? SW : (!unit && !c.flags[7]) ? META : WEIGHT0;
        if (unit) sw <= F_ONE;
        wait_n <= 8'(ASK + 1);
        state <= ADDRESS;
      end
      ADDRESS: begin
        waddr0 <= lane_addr(chunk, lane);
        waddr1 <= lane_addr(chunk + step, lane);
        case (fetch)
          SW: addr <= sw_addr;
          META: addr <= meta_addr;
          WEIGHT0: addr <= lane_addr(chunk, lane);
          default: addr <= lane_addr(chunk + step, lane);
        endcase
        state <= REQUEST;
      end
      REQUEST: if (b_gnt) begin offset <= addr[DL-1:0]; state <= RECEIVE; end
      RECEIVE: if (b_rvalid) begin
        case (fetch)
          SW: begin
            sw <= b_rdata[8*int'(offset) +: 32];
            fetch <= c.flags[7] ? WEIGHT0 : META;
            addr <= c.flags[7] ? waddr0 : meta_addr;
            state <= REQUEST;
          end
          META: begin
            meta <= 64'(b_rdata >> (8*int'(offset)));
            fetch <= WEIGHT0; addr <= waddr0; state <= REQUEST;
          end
          WEIGHT0: begin
            w0 <= b_rdata;
            if (wide) begin fetch <= WEIGHT1; addr <= waddr1; state <= REQUEST; end
            else state <= ACT_WAIT;
          end
          WEIGHT1: begin w1 <= b_rdata; state <= ACT_WAIT; end
        endcase
      end
      ACT_WAIT: if (wait_n == 0) begin i <= '0; state <= TERMS; end
      TERMS: begin
        i <= i + 1'b1;
        phase <= (phase == 3'(LAT-1)) ? '0 : phase + 1'b1;
        if (&i) begin
          if (k == kb - 1'b1) state <= DRAIN;
          else begin k <= k + 1'b1; state <= PLAN; end
        end
      end
      DRAIN: if (decode_v == 0 && !term_v && pv == 0) begin ri <= 1; state <= REDUCE; end
      REDUCE, SCALE_A, SCALE_W, ACCUM: begin op <= state; delay_n <= 3'(LAT-1); state <= MAC_WAIT; end
      MAC_WAIT: if (delay_n != 0) delay_n <= delay_n - 1'b1;
                else case (op)
                  REDUCE: if (ri == 3'(LAT-1)) state <= SCALE_A;
                          else begin ri <= ri + 1'b1; state <= REDUCE; end
                  SCALE_A: state <= SCALE_W;
                  SCALE_W: begin
                    j <= '0; old_addr <= row0; t_addr <= row0;
                    state <= acc ? READ_OLD : WRITE;
                  end
                  default: begin j <= '0; t_addr <= row0; state <= WRITE; end
                endcase
      READ_OLD, READ_ALPHA: if (t_take) begin
        read_alpha <= state == READ_ALPHA;
        state <= t_lost ? READ_WAIT : READ_DATA;
      end
      READ_WAIT: if (!t_lost) state <= READ_DATA;
      READ_DATA: if (ascale && !read_alpha) begin t_addr <= alpha0 + 32'(j); state <= READ_ALPHA; end
                 else if (last_j) begin j <= '0; state <= ACCUM; end
                 else begin
                   j <= j + 1'b1; old_addr <= old_addr + stride; t_addr <= old_addr + stride;
                   state <= READ_OLD;
                 end
      WRITE, MAX_WRITE: if (t_gnt) begin
        if (!last_j) begin
          j <= j + 1'b1;
          t_addr <= t_addr + ((state == MAX_WRITE) ? 32'd1 : stride);
        end else begin
          j <= '0;
          if (!last_n) begin n <= n + 1'b1; state <= ROW_START; end
          else if (rmax && state == WRITE) begin t_addr <= max0; state <= MAX_WRITE; end
          else if (int'(r0) + MCOLS < int'(m)) begin r0 <= r0 + 8'(MCOLS); n <= '0; state <= ROW_START; end
          else begin done <= 1'b1; state <= IDLE; end
        end
      end
      default: state <= IDLE;
    endcase
    if (state inside {ADDRESS, REQUEST, RECEIVE, ACT_WAIT} && wait_n != 0) wait_n <= wait_n - 1'b1;
  end
endmodule


// The sequencer starts and releases MMs independently, in issue order. Prefetch on the
// integer array can run ahead of release. A change of array waits for the last writer,
// and an FP command starts only after its ACT and TMEM dependencies clear.
module otpu_mx_issue
  import otpu_pkg::*;
#(parameter int QD = 4) (
  input  logic clk, rst, start, go,
  input  cmd_t cmd,
  output logic rdy, done,
  output cmd_t head,
  output logic int_start, int_go, fp_start, fp_busy,
  input  logic int_rdy, int_done, fp_done
);
  localparam int DEPTH = 1 << $clog2(QD), AB = $clog2(DEPTH), CB = $clog2(2*DEPTH + 4);
  cmd_t q [DEPTH];
  logic [AB:0] w, r;
  logic [CB-1:0] live, held, released;
  wire nonempty = w != r;
  assign head = q[r[AB-1:0]];
  assign rdy = w - r < (AB+1)'(DEPTH);
  assign done = int_done || fp_done;
  assign int_start = nonempty && !fp_busy && head.op == OP_MM && int_rdy;
  assign int_go = held != 0 && released != 0;
  assign fp_start = nonempty && !fp_busy && head.op == OP_MMF && live == 0 && released != 0;
  always_ff @(posedge clk) begin
    if (start) q[w[AB-1:0]] <= cmd;
    if (rst) begin
      r <= '0; w <= '0; live <= '0; held <= '0; released <= '0; fp_busy <= 1'b0;
    end else begin
      if (start) w <= w + 1'b1;
      if (int_start || fp_start) r <= r + 1'b1;
      live <= live + CB'(int_start) - CB'(int_done);
      held <= held + CB'(int_start) - CB'(int_go);
      released <= released + CB'(go) - CB'(int_go || fp_start);
      if (fp_start || fp_done) fp_busy <= fp_start;
    end
  end
endmodule
