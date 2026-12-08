// Floating MXU. Broadcast one activation block to MCOLS independent output channels.
// Each column has D spatial MACs with six ordered partial sums. Issue consecutive
// tiles for all activation rows in consecutive cycles. Between K blocks the window
// drains before its partials are read again. Port W supplies grouped floating
// weights. Port B supplies scales and the other layouts in request order.
module otpu_mxf
  import otpu_pkg::*;
  import otpu_fp::*;
#(
  parameter int D = 128, MCOLS = 8, ROWS = MCOLS, TL = MCOLS, WG = 8, AW = 36, ASK = 16,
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
  output logic                   w_req,
  output logic [WA-1:0]          w_addr,
  input  logic                   w_gnt, w_valid,
  input  logic [MCOLS*D*8-1:0]   w_data,
  output logic                   b_req,
  input  logic                   b_gnt, b_rvalid,
  output logic [WA-1:0]          b_addr,
  input  logic [D*8-1:0]         b_rdata,
  output logic                   t_re, t_we,
  output logic [31:0]            t_addr, t_data,
  input  logic                   t_take, t_lost, t_gnt,
  output logic [MCOLS-1:0]       v_we,
  output logic [31:0]            v_addr,
  output logic [MCOLS-1:0][31:0] v_data,
  input  logic [31:0]            t_q
);
  localparam int DL = $clog2(D), LG = $clog2(WG);
  localparam int CW = MCOLS > 1 ? $clog2(MCOLS) : 1;
  localparam int LAT = 6, PIPE = LAT * ((D+LAT-1)/LAT);
  localparam int SLOTS = 16, TW = $clog2(SLOTS), RW = ROWS > 1 ? $clog2(ROWS) : 1;
  localparam int LW = $clog2(4*MCOLS);
  typedef enum logic [5:0] {IDLE, WINDOW, ACT_READ, ACT_WAIT, ACT_LATCH, TILE, BASE,
                            PLAN, ADDRESS, REQUEST, RETURN_WAIT, ISSUE, DRAIN, EP_TILE,
                            REDUCE, SCALE_A, SCALE_W, ACCUM, MAC_WAIT, READ_OLD,
                            READ_ALPHA, READ_WAIT, READ_DATA, WRITE, MAX_WRITE,
                            GROUP_BASE, GROUP_SCALE, GROUP_WAIT, WEIGHT_WAIT, EP_START,
                            EP_STREAM, EP_FLUSH, VECTOR_WRITE} state_t;
  typedef enum logic [1:0] {SW, META, WEIGHT0, WEIGHT1} fetch_t;
  typedef struct packed {
    fetch_t        kind;
    logic [CW-1:0] col;
    logic [DL-1:0] offset;
  } tag_t;
  state_t state, op;
  fetch_t fetch;
  cmd_t c;
  wire [2:0] wf = c.flags[6:4];
  wire four = wf inside {3'd1, 3'd2, 3'd3};
  wire wide = wf inside {3'd4, 3'd5};
  wire grouped = c.lg != 0, kt = grouped && c.w5[0];
  wire unit = c.flags[0], acc = c.flags[1], rmax = c.flags[2], ascale = c.flags[3];
  wire need_meta = !wf[2] && !unit && !c.flags[7];
  wire [7:0] kb = c.w4[23:16];
  logic [7:0] row, k, wait_n;
  logic [15:0] base_n;
  wire last_row = row + 1'b1 == c.w6[23:16];
  wire [RW-1:0] row_id = RW'(row);
  logic [TW-1:0] tile;
  logic [CW-1:0] col;
  wire [16:0] tile_n = 17'(base_n) + 17'(tile)*MCOLS;
  wire [16:0] n = tile_n + 17'(col);
  wire last_col = int'(col)+1 == MCOLS || n+1 >= 17'(c.w4[15:0]);
  wire last_tile = (&tile) || tile_n+MCOLS >= 17'(c.w4[15:0]);
  wire last_window = tile_n+MCOLS >= 17'(c.w4[15:0]);
  wire tail = kt && k == kb-1'b1;
  wire native_w = WG == MCOLS && WG > 1 && D >= 4*MCOLS && wf[2] && c.lg == LG &&
                  (unit || ((cmd_a(c,2) | AW'(c.w7)) & AW'(4*MCOLS-1)) == 0);
  logic [TW:0] ntiles;
  wire [16:0] remaining = 17'(c.w4[15:0]) - 17'(base_n);
  wire [15:0] group_n = 16'(n >> c.lg);
  wire [15:0] row_n = 16'(n) & ((16'd1 << c.lg)-1'b1);
  wire [15:0] lane = four && grouped ? row_n >> 1 : row_n;
  wire [AW-1:0] step = AW'(D) << (grouped ? LG : 0);
  logic [AW-1:0] data_base, scale_base, chunk, sw_addr, meta_addr, waddr0, waddr1;
  function automatic logic [AW-1:0] lane_addr(input logic [AW-1:0] base, input logic [15:0] ln);
    logic [AW-1:0] h;
    h = '0;
    if (CHASH && WG > 1 && grouped)
      for (int b = DL+LG; b < AW; b++) h[(b-DL-LG) % ((LG == 0) ? 1 : LG)] ^= base[b];
    return base + ((AW'(ln) ^ h) << DL);
  endfunction
  logic [AW-1:0] addr;
  always_comb case (fetch)
    SW:      addr = sw_addr;
    META:    addr = meta_addr;
    WEIGHT0: addr = waddr0;
    default: addr = waddr1;
  endcase
  logic [AW-1:0] group_scale;
  logic [TW:0] sw_issued, sw_received;
  logic [DL-1:0] offsets [SLOTS];
  wire scale_req = state == GROUP_SCALE;
  wire scale_reply = b_rvalid && state inside {GROUP_SCALE,GROUP_WAIT} && sw_received != sw_issued;
  wire [AW-1:0] read_addr = scale_req ? group_scale : addr;
  assign b_req = state == REQUEST || scale_req;
  assign b_addr = WA'((read_addr & ~AW'(D-1)) >> 2);
  assign act_blk = 16'(c.w6[31:24]) + 16'(k);
  assign act_grp = 8'(int'(row) / MCOLS);
  wire [CW-1:0] bank = CW'(int'(row) % MCOLS);
  for (genvar j = 0; j < MCOLS; j++)
    assign act_ren[j] = state == ACT_READ && int'(act_grp)*MCOLS+j < int'(c.w6[23:16]);

  // The QACT integer record stores a signed coefficient times 2^-d.
  function automatic f32_t int_scale(input logic signed [15:0] v, input logic [7:0] d);
    logic [15:0] mag, norm;
    logic [3:0] top;
    logic [7:0] e;
    mag = v[15] ? -v : v;
    top = '0;
    for (int b = 0; b < 16; b++)
      if (mag[b]) top = 4'(b);
    norm = mag << (4'd15-top);
    e = 8'd127 + 8'(top);
    return (mag == 0 || e <= d) ? {v[15],31'd0} : {v[15],(e-d),norm[14:0],8'd0};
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

  logic [63:0] rec;
  f32_t sa [ROWS];
  logic [PIPE-1:0][RW-1:0] rows;
  logic act_valid;
  logic [RW-1:0] act_row;
  always_ff @(posedge clk) begin
    act_valid <= !rst && state == ACT_LATCH;
    act_row <= row_id;
  end
  f32_t activation [D];
  wire [3:0] af = (rec[63:36] == ACT_MARK[31:4]) ? rec[35:32] : AF_INT;
  for (genvar i = 0; i < D; i++) begin : g_act
    logic [15:0] raw;
    f32_t mem [ROWS];
    if (i < LAT) assign activation[i] = mem[row_id];
    else assign activation[i] = mem[rows[(i/LAT)*LAT-1]];
    always_ff @(posedge clk) begin
      raw <= {act_high[8*(int'(bank)*D+i) +: 8], act_low[8*(int'(bank)*D+i) +: 8]};
      if (act_valid)
        mem[act_row] <= af == AF_INT ? int_scale(16'($signed(raw[7:0])), rec[32+8*(i/(D/4)) +: 8])
                                      : act_unpack(raw, af);
    end
  end
  always_ff @(posedge clk) begin
    rec <= act_scale[64*int'(bank) +: 64];
    if (act_valid && k == 0) sa[act_row] <= rec[31:0];
  end

  // A tile stays allocated until its last reply has passed the weight decoder.
  // At most four requests per column. Pointers keep an additional wrap bit.
  tag_t tags [1<<LW];
  logic [LW:0] sent, received;
  wire tag_t reply = tags[received[LW-1:0]];
  wire take_reply = b_rvalid && received != sent && state inside {BASE,PLAN,ADDRESS,REQUEST,RETURN_WAIT};
  logic [63:0] meta [MCOLS];
  f32_t scale [SLOTS][MCOLS];
  wire [D*8-1:0] aligned = b_rdata >> (8*int'(reply.offset));
  logic [D*8-1:0] beat;
  logic [63:0] factors;
  logic [CW-1:0] dest [3];
  logic [2:0] dv, upper;
  logic nibble, tail_odd;
  always_ff @(posedge clk) begin
    if (state == TILE || rst) begin sent <= '0; received <= '0; end
    else begin
      if (state == REQUEST && b_gnt) begin
        tags[sent[LW-1:0]] <= '{fetch, col, addr[DL-1:0]};
        sent <= sent+1'b1;
      end
      if (take_reply) begin
        received <= received+1'b1;
        if (reply.kind == META) meta[reply.col] <= aligned[63:0];
      end
    end
    dv <= rst ? '0 : {dv[1:0], take_reply && reply.kind inside {WEIGHT0,WEIGHT1}};
    upper <= {upper[1:0],reply.kind == WEIGHT1};
    dest[0] <= reply.col; dest[1] <= dest[0]; dest[2] <= dest[1];
    beat <= b_rdata;
    factors <= meta[reply.col];
    nibble <= 1'(tile_n + 17'(reply.col));
    tail_odd <= 1'((tile_n + 17'(reply.col)) >> c.lg);
  end

  // One port-B line holds the floating group's row scales. Port W fetches
  // each full WG x D-byte chunk through the integer array's channel FIFO.
  // The FIFO returns ordered groups after every channel has supplied its beat.
  wire [MCOLS*32-1:0] scale_words = (MCOLS*32)'(b_rdata >> (8*int'(offsets[TW'(sw_received)])));
  for (genvar j = 0; j < MCOLS; j++) begin : g_scale
    always_ff @(posedge clk) begin
      if (scale_reply) scale[TW'(sw_received)][j] <= scale_words[32*j +: 32];
      else if (take_reply && reply.kind == SW && int'(reply.col) == j)
        scale[tile][j] <= aligned[31:0];
    end
  end
  typedef enum logic [1:0] {W_IDLE, W_BASE, W_OFFSET, W_STREAM} wstate_t;
  wstate_t ws;
  logic [AW-1:0] window_addr, weight_addr, weight_next;
  logic [TW-1:0] w_tile, rx_tile, rx_slot;
  logic w_half, rx_half, rx_upper, rx_valid, loaded;
  wire load_block = native_w && state == ACT_READ && row == 0;
  assign w_req = ws == W_STREAM;
  assign w_addr = WA'((w_half ? weight_next : weight_addr) >> 2);
  always_ff @(posedge clk) begin
    rx_valid <= !rst && native_w && w_valid;
    rx_slot <= rx_tile;
    rx_upper <= rx_half;
    if (rst) begin ws <= W_IDLE; loaded <= 1'b0; end
    else if (load_block) begin
      ws <= W_BASE;
      rx_tile <= '0; rx_half <= 1'b0; loaded <= 1'b0;
    end else begin
      case (ws)
        W_BASE: begin
          window_addr <= AW'(cmd_a(c,1)) + AW'(base_n >> LG)*AW'(c.w5);
          ws <= W_OFFSET;
        end
        W_OFFSET: begin
          weight_addr <= window_addr + (AW'(k) << (DL+LG+int'(wide)));
          weight_next <= window_addr + (AW'(k) << (DL+LG+int'(wide))) + AW'(D*WG);
          w_tile <= '0; w_half <= 1'b0;
          ws <= W_STREAM;
        end
        W_STREAM: if (w_gnt) begin
          if (wide && !w_half) w_half <= 1'b1;
          else begin
            weight_addr <= weight_addr + AW'(c.w5);
            weight_next <= weight_next + AW'(c.w5);
            w_half <= 1'b0;
            w_tile <= w_tile+1'b1;
            if ((TW+1)'(w_tile)+1'b1 == ntiles) ws <= W_IDLE;
          end
        end
        default: ;
      endcase
      if (w_valid && native_w) begin
        if (!wide || rx_half) rx_tile <= rx_tile+1'b1;
        rx_half <= wide && !rx_half;
      end
      if (rx_valid && (!wide || rx_upper) && (TW+1)'(rx_slot)+1'b1 == ntiles)
        loaded <= 1'b1;
    end
  end

  // Keep the independent output tiles in local weight RAM. A MAC reads its tile
  // when the preceding group of six has produced its partial. The activation
  // block is shared by the entire window and stays live until the array drains.
  logic [PIPE-1:0][TW-1:0] slot;
  f32_t weight [MCOLS][D];
  for (genvar i = 0; i < D; i++) begin : g_decode
    wire [7:0] byte_w = beat[8*i +: 8];
    wire [7:0] tail_w = tail_odd ? beat[8*(D/2+i%(D/2)) +: 8] : beat[8*(i%(D/2)) +: 8];
    wire [7:0] packed_w = k[0] ? beat[8*(D/2+i/2) +: 8] : beat[8*(i/2) +: 8];
    wire [7:0] w = tail ? tail_w : four && !grouped ? packed_w : byte_w;
    wire [3:0] half_w = (grouped ? nibble : 1'(i)) ? w[7:4] : w[3:0];
    wire [7:0] nv = factors[8*(i/(D/8)) +: 8];
    logic signed [7:0] val;
    logic [5:0] mult;
    logic [7:0] dw, dw_q;
    logic [15:0] code;
    logic signed [15:0] coeff;
    f32_t fw;
    always_ff @(posedge clk) begin
      val <= four ? dec4(half_w, wf != 3'd1) : $signed(w);
      mult <= !need_meta || !four ? 6'd1 : wf == 3'd3 ? {2'd0,|nv[6:3],nv[2:0]}
                                                     : factors[8+6*(i/(D/4)) +: 6];
      dw <= !need_meta ? 8'd0 : wf == 3'd3 ? 8'd15-(nv[6:3]==0 ? 8'd1 : 8'(nv[6:3])) : factors[7:0];
      code <= wide ? beat[16*(i%(D/2)) +: 16] : {8'd0,byte_w};
      coeff <= 16'(val) * $signed({1'b0,mult});
      dw_q <= dw;
      fw <= act_unpack(code, 4'(wf)-4'd3);
    end
    wire [31:0] word = tail && i >= D/2 ? F_ZERO : wf[2] ? fw : int_scale(coeff,dw_q);
    wire [TW-1:0] read_slot;
    if (i < LAT) assign read_slot = tile;
    else assign read_slot = slot[(i/LAT)*LAT-1];
    for (genvar j = 0; j < MCOLS; j++) begin : g_col
      (* ram_style = "distributed" *) f32_t mem [SLOTS];
      wire [15:0] wcode = wide ? w_data[j*D*8+16*(i%(D/2)) +: 16]
                               : {8'd0,w_data[j*D*8+8*i +: 8]};
      f32_t wf32;
      always_ff @(posedge clk) begin
        wf32 <= act_unpack(wcode, 4'(wf)-4'd3);
        if (native_w) begin
          if (rx_valid && (!wide || rx_upper == (i >= D/2))) mem[rx_slot] <= wf32;
        end else if (dv[2] && int'(dest[2]) == j && (!wide || upper[2] == (i >= D/2)))
          mem[tile] <= word;
      end
      assign weight[j][i] = mem[read_slot];
    end
  end

  // After a D-element block the six returned slots start at absolute phase D mod 6.
  // Keep that relative order between blocks and rotate only for the ISA's final fold.
  logic [PIPE-1:0] valid;
  logic [2:0] zero_slot, ri, folds, delay_n;
  f32_t old [MCOLS], sum [MCOLS], ep [MCOLS], alpha, row_max [ROWS];
  f32_t partial [MCOLS][LAT][1<<(RW+TW)];
  wire [RW+TW-1:0] context_rd = {row_id,tile};
  wire [RW+TW-1:0] context_wr = {rows[PIPE-1],slot[PIPE-1]};
  function automatic logic [2:0] next_slot(input logic [2:0] s);
    return s == 5 ? 3'd0 : s+1'b1;
  endfunction
  // The plain epilogue streams independent outputs through each column's first
  // MAC. Finish a complete pass before the next reads its rounded FP32 results.
  logic [LAT-1:0] ep_valid;
  logic [LAT-1:0][RW+TW-1:0] ep_ctx;
  logic [31:0] vector_row;
  wire epilogue = state inside {REDUCE,SCALE_A,SCALE_W,ACCUM,EP_STREAM};
  wire vector_ep = TL >= MCOLS && !acc && !rmax;
  always_ff @(posedge clk) begin
    ep_valid <= rst ? '0 : {ep_valid[LAT-2:0],state == EP_STREAM};
    ep_ctx <= {ep_ctx[LAT-2:0],context_rd};
  end
  always_ff @(posedge clk) begin
    valid <= rst ? '0 : {valid[PIPE-2:0],state == ISSUE};
    slot <= {slot[PIPE-2:0],tile};
    rows <= {rows[PIPE-2:0],row_id};
  end
  for (genvar j = 0; j < MCOLS; j++) begin : g_col
    f32_t seed [LAT], result [LAT], ea, eb, ec;
    f32_t ep_sum [1<<(RW+TW)];
    always_ff @(posedge clk)
      if (ep_valid[LAT-1]) ep_sum[ep_ctx[LAT-1]] <= ep[j];
    assign v_we[j] = state == VECTOR_WRITE && tile_n+j < 17'(c.w4[15:0]);
    assign v_data[j] = ep_sum[context_rd];
    for (genvar s = 0; s < LAT; s++) begin : g_part
      assign seed[s] = k == 0 ? F_ZERO : partial[j][s][context_rd];
      always_ff @(posedge clk)
        if (valid[PIPE-1]) partial[j][s][context_wr] <= result[s];
    end
    always_comb begin
      ea = F_ONE; eb = partial[j][ri][context_rd]; ec = sum[j];
      case (state)
        EP_STREAM: begin
          ec = folds == 1 ? partial[j][zero_slot][context_rd] : ep_sum[context_rd];
          if (folds >= LAT) begin
            ea = ep_sum[context_rd];
            eb = folds == LAT ? sa[row_id] : unit ? F_ONE : scale[tile][j];
            ec = 32'h80000000;
          end
        end
        SCALE_A: begin ea = sum[j]; eb = sa[row_id]; ec = 32'h80000000; end
        SCALE_W: begin ea = sum[j]; eb = unit ? F_ONE : scale[tile][j]; ec = 32'h80000000; end
        ACCUM: begin ea = old[j]; eb = ascale ? alpha : F_ONE; end
        default: ;
      endcase
    end
    otpu_mxf_dot #(.D(D)) u_dot (.clk, .a(activation), .b(weight[j]), .seed, .result,
                                 .epilogue, .ea, .eb, .ec, .ep(ep[j]));
    always_ff @(posedge clk) begin
      if (state == EP_TILE) sum[j] <= partial[j][zero_slot][context_rd];
      if (state == MAC_WAIT && delay_n == 0) sum[j] <= ep[j];
      if (state == READ_DATA && op == READ_OLD && int'(col) == j) old[j] <= t_q;
    end
  end

  logic [31:0] row_start, max_addr;
  assign t_re = state inside {READ_ALPHA,READ_OLD};
  assign t_we = state inside {WRITE,MAX_WRITE};
  assign t_data = state == MAX_WRITE ? row_max[row_id] : sum[col];
  always_ff @(posedge clk) begin
    row_start <= c.w3 + 32'(row)*32'(c.w6[15:0]);
    max_addr <= c.w3 + 32'(c.w6[23:16])*32'(c.w6[15:0]) + 32'(row);
    done <= 1'b0;
    if (scale_reply) sw_received <= sw_received+1'b1;
    if (rst) state <= IDLE;
    else case (state)
      IDLE: if (start) begin c <= cmd; row <= '0; base_n <= '0; state <= WINDOW; end
      WINDOW: begin
        row <= '0; k <= '0; zero_slot <= '0;
        ntiles <= remaining >= SLOTS*MCOLS ? (TW+1)'(SLOTS) : (TW+1)'((remaining+MCOLS-1)/MCOLS);
        state <= native_w && !unit ? GROUP_BASE : ACT_READ;
      end
      GROUP_BASE: begin
        group_scale <= AW'(cmd_a(c,2)) + AW'(base_n >> LG)*AW'(c.w7);
        sw_issued <= '0; sw_received <= '0; state <= GROUP_SCALE;
      end
      GROUP_SCALE: if (b_gnt) begin
        offsets[TW'(sw_issued)] <= group_scale[DL-1:0];
        sw_issued <= sw_issued+1'b1;
        group_scale <= group_scale + AW'(c.w7);
        if (sw_issued+1'b1 == ntiles) state <= GROUP_WAIT;
      end
      GROUP_WAIT: if (sw_received == ntiles) state <= ACT_READ;
      WEIGHT_WAIT: if (loaded) begin tile <= '0; state <= ISSUE; end
      ACT_READ: begin tile <= '0; wait_n <= 8'(ASK+2); state <= ACT_WAIT; end
      ACT_WAIT: if (wait_n == 0) state <= ACT_LATCH; else wait_n <= wait_n-1'b1;
      ACT_LATCH: if (last_row) begin row <= '0; state <= native_w ? WEIGHT_WAIT : TILE; end
                 else begin row <= row+1'b1; if (int'(bank)+1 == MCOLS) state <= ACT_READ; end
      TILE: begin col <= '0; state <= BASE; end
      BASE: begin
        data_base <= AW'(cmd_a(c,1)) + AW'(kt ? group_n >> 1 : group_n)*AW'(c.w5 & ~32'd1);
        scale_base <= AW'(cmd_a(c,2)) + AW'(group_n)*AW'(c.w7);
        state <= PLAN;
      end
      PLAN: begin
        logic [AW-1:0] ci, entry, header;
        ci = wide ? AW'(k) << 1 : four && !grouped ? AW'(k >> 1) : AW'(k);
        if (kt && group_n[0] && !tail) ci = ci + AW'(kb);
        chunk <= data_base + (ci << (DL+(grouped ? LG : 0)));
        sw_addr <= scale_base + (AW'(row_n) << 2);
        header = AW'(4) << c.lg;
        if (wf == 3'd3) header = (grouped ? AW'(8) : AW'(16)) << c.lg;
        else if (four && !grouped) header = AW'(8);
        entry = AW'(c.w4[31:24]) + (kt && group_n[0] ? (tail ? '0 : AW'(k)+1'b1) : AW'(k));
        entry = (entry << c.lg) + AW'(row_n);
        meta_addr <= scale_base + header + (entry << (wf == 3'd3 ? 3 : four ? 2 : 0));
        fetch <= !unit && k == 0 ? SW : need_meta ? META : WEIGHT0;
        state <= ADDRESS;
      end
      ADDRESS: begin
        waddr0 <= lane_addr(chunk,lane);
        waddr1 <= lane_addr(chunk+step,lane);
        state <= REQUEST;
      end
      REQUEST: if (b_gnt) begin
        case (fetch)
          SW: fetch <= need_meta ? META : WEIGHT0;
          META: fetch <= WEIGHT0;
          default: if (fetch == WEIGHT0 && wide) fetch <= WEIGHT1;
                   else if (!last_col) begin col <= col+1'b1; state <= BASE; end
                   else state <= RETURN_WAIT;
        endcase
      end
      RETURN_WAIT: if (received == sent && dv == 0) begin
        if (last_tile) begin tile <= '0; row <= '0; state <= ISSUE; end
        else begin tile <= tile+1'b1; state <= TILE; end
      end
      // Reuse all resident weights for every activation row. Issue one complete
      // D x MCOLS vector per clock until the last (row,tile) pair in the window.
      ISSUE: if (!last_tile) tile <= tile+1'b1;
             else begin
               tile <= '0;
               if (last_row) begin row <= '0; state <= DRAIN; end
               else row <= row+1'b1;
             end
      DRAIN: if (valid == 0) begin
        zero_slot <= 3'((int'(zero_slot)+LAT-(D%LAT))%LAT);
        if (k+1'b1 == kb) begin tile <= '0; state <= vector_ep ? EP_START : EP_TILE; end
        else begin k <= k+1'b1; state <= ACT_READ; end
      end
      EP_START: begin folds <= 1; ri <= next_slot(zero_slot); state <= EP_STREAM; end
      EP_STREAM: if (!last_tile) tile <= tile+1'b1;
                 else begin
                   tile <= '0;
                   if (last_row) begin row <= '0; state <= EP_FLUSH; end
                   else row <= row+1'b1;
                 end
      EP_FLUSH: if (ep_valid == 0) begin
        if (folds == LAT+1) begin
          vector_row <= c.w3+32'(base_n); v_addr <= c.w3+32'(base_n); state <= VECTOR_WRITE;
        end else begin folds <= folds+1'b1; ri <= next_slot(ri); state <= EP_STREAM; end
      end
      VECTOR_WRITE: if (t_gnt) begin
        if (!last_tile) begin tile <= tile+1'b1; v_addr <= v_addr+MCOLS; end
        else if (!last_row) begin
          tile <= '0; row <= row+1'b1;
          v_addr <= vector_row+32'(c.w6[15:0]); vector_row <= vector_row+32'(c.w6[15:0]);
        end else if (!last_window) begin base_n <= base_n+16'(SLOTS*MCOLS); state <= WINDOW; end
        else begin done <= 1'b1; state <= IDLE; end
      end
      EP_TILE: begin
        folds <= 1; ri <= next_slot(zero_slot); col <= '0; state <= REDUCE;
      end
      REDUCE, SCALE_A, SCALE_W, ACCUM: begin op <= state; delay_n <= 3'(LAT-1); state <= MAC_WAIT; end
      MAC_WAIT: if (delay_n != 0) delay_n <= delay_n-1'b1;
                else case (op)
                  REDUCE: if (folds == LAT-1) state <= SCALE_A;
                          else begin folds <= folds+1'b1; ri <= next_slot(ri); state <= REDUCE; end
                  SCALE_A: state <= SCALE_W;
                  SCALE_W: begin
                    t_addr <= acc && ascale ? c.w2+32'(row) : row_start+32'(tile_n);
                    state <= acc ? (ascale ? READ_ALPHA : READ_OLD) : WRITE;
                  end
                  default: begin t_addr <= row_start+32'(tile_n); state <= WRITE; end
                endcase
      READ_OLD, READ_ALPHA: if (t_take) begin op <= state; state <= t_lost ? READ_WAIT : READ_DATA; end
      READ_WAIT: if (!t_lost) state <= READ_DATA;
      READ_DATA: if (op == READ_ALPHA) begin alpha <= t_q; t_addr <= row_start+32'(tile_n); state <= READ_OLD; end
                 else if (last_col) begin col <= '0; state <= ACCUM; end
                 else begin col <= col+1'b1; t_addr <= t_addr+1'b1; state <= READ_OLD; end
      WRITE: if (t_gnt) begin
        row_max[row_id] <= n == 0 ? sum[col] : fp_max(row_max[row_id],sum[col]);
        if (!last_col) begin col <= col+1'b1; t_addr <= t_addr+1'b1; end
        else if (!last_tile) begin tile <= tile+1'b1; state <= EP_TILE; end
        else if (last_window && rmax) begin t_addr <= max_addr; state <= MAX_WRITE; end
        else if (!last_row) begin row <= row+1'b1; tile <= '0; state <= EP_TILE; end
        else if (!last_window) begin base_n <= base_n+16'(SLOTS*MCOLS); state <= WINDOW; end
        else begin done <= 1'b1; state <= IDLE; end
      end
      MAX_WRITE: if (t_gnt) begin
        if (!last_row) begin row <= row+1'b1; tile <= '0; state <= EP_TILE; end
        else begin done <= 1'b1; state <= IDLE; end
      end
      default: state <= IDLE;
    endcase
  end

`ifndef SYNTHESIS
  // Count cycles when every physical K stage is processing a useful product in
  // every output channel. Exclude masked N lanes, K tails, bubbles and the epilogue.
  wire full_issue = state == ISSUE && !tail && tile_n+MCOLS <= 17'(c.w4[15:0]);
  logic [PIPE-1:0] full;
  logic [(D+LAT-1)/LAT-1:0] working;
  assign working[0] = full_issue;
  for (genvar g = 1; g < (D+LAT-1)/LAT; g++) assign working[g] = full[g*LAT-1];
  int unsigned full_cycles, issued, chunks;
  bit profile;
  initial profile = $test$plusargs("mxf_profile");
  always @(posedge clk) begin
    if (rst || start) begin
      full <= '0; full_cycles <= 0; issued <= 0; chunks <= 0;
    end else if (profile) begin
      full <= {full[PIPE-2:0],full_issue};
      if (&working) full_cycles <= full_cycles + 1;
      if (state == ISSUE) issued <= issued + 1;
      if (w_req && w_gnt) chunks <= chunks + 1;
      if (done) $display("MMF issued=%0d full=%0d chunks=%0d", issued, full_cycles, chunks);
    end
  end
`endif
endmodule


// A column of the floating array consumes a complete K block on each issue.
// Lane i continues the FP32 partial from lane i-6. Its weight port follows the
// same tile through the array. Activations are stationary for the whole window.
// The last six products are the inputs in K order for the next block, including
// when D is not a multiple of six. The first cell also runs the drained epilogue.
module otpu_mxf_dot
  import otpu_fp::*;
#(parameter int D = 128) (
  input  logic clk,
  input  f32_t a [D], b [D], seed [6],
  output f32_t result [6],
  input  logic epilogue,
  input  f32_t ea, eb, ec,
  output f32_t ep
);
  localparam int LAT = 6, STAGES = (D + LAT - 1) / LAT;
  f32_t p [D];
  for (genvar i = 0; i < D; i++) begin : g_k
    f32_t cr;
    if (i < LAT) assign cr = seed[i];
    else assign cr = p[i-LAT];
    otpu_fp_mac u_mac (.clk, .en(1'b1), .a(i == 0 && epilogue ? ea : a[i]),
                       .b(i == 0 && epilogue ? eb : b[i]), .c(i == 0 && epilogue ? ec : cr),
                       .p(p[i]));
  end
  assign ep = p[0];
  for (genvar s = 0; s < LAT; s++) begin : g_result
    localparam int I = D - LAT + s;
    otpu_skew #(.W(32), .N((STAGES-1-I/LAT)*LAT)) u_align (
      .clk, .en(1'b1), .d(p[I]), .q(result[s]));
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
