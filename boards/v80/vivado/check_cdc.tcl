# A scoped Tcl constraint can emit a warning and still let opt_design run.
# Count the bridges, lane RAMs and posted-count buses that actually matched.
if {[info exists ::otpu::fail] && [llength $::otpu::fail]} {error [join $::otpu::fail "\n"]}
foreach name {otpu_hbm_ch v80_count} {
  if {![info exists ::otpu::ok($name)] || $::otpu::ok($name) != 8} {
    error "$name: expected crossings for eight HBM channels"
  }
}
if {![info exists ::otpu::ok(v80_cal)] || $::otpu::ok(v80_cal) != 1} {
  error "expected the V80 memory-ready status crossing"
}
set stages [get_cells -quiet -hier -filter {ORIG_REF_NAME == otpu_mxu_stage || REF_NAME == otpu_mxu_stage}]
if {![llength $stages] || ![info exists ::otpu_mxu_stage_ok] || $::otpu_mxu_stage_ok != [llength $stages]} {
  error "expected constrained crossings for all [llength $stages] MXU posted-beat stages"
}

# Balance the two outputs of mem_clock at their global buffer output nets. The
# pump bank pins identify the clock trees actually driving the memory on this build.
set pumps [get_cells -quiet -hier -filter {ORIG_REF_NAME == otpu_pump_bank || REF_NAME == otpu_pump_bank}]
if {![llength $pumps]} {error "missing V80 double-clocked TMEM banks"}
set roots {}
foreach pin {clk clk_f} {
  set nets [get_nets -segments -of_objects [get_pins [lindex $pumps 0]/$pin]]
  set driver [get_pins -leaf -of_objects $nets -filter {DIRECTION == OUT}]
  set buffer [get_cells -of_objects $driver]
  if {[llength $driver] != 1 || ![string match *BUFG* [get_property REF_NAME $buffer]]} {
    error "expected one global clock buffer driving TMEM $pin, found $driver"
  }
  lappend roots [get_nets -of_objects $driver]
}
if {[lindex $roots 0] eq [lindex $roots 1]} {error "TMEM clk and clk_f share one clock net"}
set_property CLOCK_DELAY_GROUP otpu_tmem $roots
puts "V80 TMEM matched clock trees: $roots"
