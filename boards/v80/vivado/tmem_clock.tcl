# Trace both TMEM clocks from the pumped banks to their shared leaf divider.
set pumps [get_cells -quiet -hier -filter {ORIG_REF_NAME == otpu_pump_bank || REF_NAME == otpu_pump_bank}]
if {![llength $pumps]} {error "missing V80 double-clocked TMEM banks"}
set roots {}
foreach {pin output} {clk O2 clk_f O1} {
  set nets [get_nets -segments -of_objects [get_pins [lindex $pumps 0]/$pin]]
  set driver [get_pins -leaf -of_objects $nets -filter {DIRECTION == OUT}]
  set buffer [get_cells -of_objects $driver]
  if {[llength $driver] != 1 || [get_property REF_NAME $buffer] ne "MBUFGCE" ||
      [get_property REF_PIN_NAME $driver] ne $output} {
    error "expected MBUFGCE $output driving TMEM $pin, found $driver"
  }
  lappend roots $buffer
}
if {[lindex $roots 0] ne [lindex $roots 1]} {error "TMEM clocks use separate MBUFGCEs"}
puts "V80 TMEM clk and clk_f share [lindex $roots 0] (O2 and O1)"
