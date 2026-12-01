# The posted-weight completion count crosses from the final aclk stage
# to the native adapter's first Gray synchronizer on clk (one bus per channel).
for {set j 0} {$j < 8} {incr j} {
  set d [get_cells -quiet "u_board/u_mem/g_pc.pg1_reg?$j?\[*\]"]
  set g [get_cells -quiet "g_ch?$j?.u_br/u_cs/p_g_reg\[*\]"]
  for {set i 0} {[llength [set pipe [get_cells -quiet "u_board/u_xs/g_pc?$j?.u_p/g_pipe.g_s?$i?.r_reg\[*\]"]]]} {incr i} {
    set g $pipe
  }
  namespace eval ::otpu {}
  if {![llength $d] || [llength $g] != [llength $d]} {
    lappend ::otpu::fail "V80 HBM channel $j: [llength $g] posted-count bits to [llength $d] synchronizers"
    continue
  }
  set launch [get_clocks -of_objects [get_pins -of_objects [lindex $g 0] -filter {REF_PIN_NAME == C}]]
  set capture [get_clocks -of_objects [get_pins -of_objects [lindex $d 0] -filter {REF_PIN_NAME == C}]]
  set ta [get_property PERIOD $launch]
  set tc [get_property PERIOD $capture]
  set_max_delay -datapath_only -from $g -to $d $ta
  set_bus_skew -from $g -to $d [expr {min($ta,$tc)}]
  incr ::otpu::ok(v80_count)
}
