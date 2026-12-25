// Minimalist Flat 120mm Tail Fan Bracket for Dual Gigabyte RTX 3090
// No duct, no funnel — just a sleek 4mm flat frame + slotted M3 anti-sag tabs
// to bolt a 120mm fan flush against the tail end of both GPUs.
// Prints in ~15-20 min flat on the bed, ZERO supports.
// Material: PETG, ASA, or ABS (do NOT use PLA).

/* [Fan Size (120mm or 92mm)] */
fan_size = 120.0;          // 120.0 or 92.0 (mm)
fan_hole_spacing = 105.0;  // 105.0 for 120mm, 82.5 for 92mm
fan_hole_d = 4.5;          // M4 fan screw clearance (mm)
fan_bore_d = 114.0;        // 114.0 for 120mm, 87.0 for 92mm
plate_thick = 4.0;         // Sleek flat plate thickness (mm)

/* [Integrated M3 Anti-Sag Mounting Tabs] */
tab_extend = 22.0;         // How far each tab extends past the fan frame (mm)
tab_width = 16.0;          // Tab width (mm)
tab_spacing_y = 56.0;      // Vertical spacing between GPU0 and GPU1 tabs (mm)
m3_slot_d = 3.4;           // M3 screw clearance (mm)

$fn = 64;

module rounded_square_2d(s, r) {
    offset(r = r)
        square([s - 2 * r, s - 2 * r], center = true);
}

module flat_fan_bracket() {
    difference() {
        union() {
            // Smooth flat fan frame
            linear_extrude(height = plate_thick)
                rounded_square_2d(fan_size, 6.0);

            // 2 integrated flat M3 anti-sag mounting tabs on the side
            for (sy = [-1, 1]) {
                translate([fan_size / 2 + tab_extend / 2 - 2.0, sy * (tab_spacing_y / 2), plate_thick / 2])
                    cube([tab_extend + 4.0, tab_width, plate_thick], center = true);
                translate([fan_size / 2 + tab_extend - 2.0, sy * (tab_spacing_y / 2), 0])
                    cylinder(h = plate_thick, d = tab_width);
            }
        }

        // Main circular airflow opening
        translate([0, 0, -0.5])
            cylinder(h = plate_thick + 1.0, d = fan_bore_d);

        // 4x M4 fan mounting holes
        for (sx = [-1, 1], sy = [-1, 1]) {
            translate([sx * fan_hole_spacing / 2, sy * fan_hole_spacing / 2, -0.5])
                cylinder(h = plate_thick + 1.0, d = fan_hole_d);
        }

        // 2x M3 adjustment slots for GPU anti-sag screws
        for (sy = [-1, 1]) {
            hull() {
                translate([fan_size / 2 + 4.0, sy * (tab_spacing_y / 2), -0.5])
                    cylinder(h = plate_thick + 1.0, d = m3_slot_d);
                translate([fan_size / 2 + tab_extend - 3.0, sy * (tab_spacing_y / 2), -0.5])
                    cylinder(h = plate_thick + 1.0, d = m3_slot_d);
            }
        }
    }
}

flat_fan_bracket();
