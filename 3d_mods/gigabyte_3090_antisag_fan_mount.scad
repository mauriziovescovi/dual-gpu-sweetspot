// Ultra-Compact 120mm Fan Mount + Focused Micro-Baffle for Dual Gigabyte RTX 3090
// Mounts vertically at the tail end of both GPUs using the M3 anti-sag holes.
// Focuses a 120mm fan (d=114mm) into a compact 110x45mm rectangular stream aimed
// directly at the inter-GPU gap + open heatsink fins, using 2 flat-printed L-brackets.
// All parts print 100% flat on the build plate with ZERO supports.
// Material: PETG, ASA, or ABS (do NOT use PLA).

/* [Fan Size] */
fan_size = 120.0;          // 120.0 or 92.0 (mm)
fan_hole_spacing = 105.0;  // 105.0 for 120mm, 82.5 for 92mm
fan_hole_d = 4.5;          // M4 fan screw clearance (mm)
fan_bore_d = 114.0;        // 114.0 for 120mm, 87.0 for 92mm
plate_thick = 4.0;         // Fan plate thickness (mm)

/* [Focused Micro-Baffle (24mm total depth)] */
baffle_depth = 24.0;       // Total nozzle projection toward GPU tail (mm)
outlet_w = 110.0;          // Width aligned along GPU height/fins (mm)
outlet_h = 45.0;           // Focused height centered on the inter-GPU gap (mm)
outlet_r = 6.0;            // Corner radius (mm)
wall = 2.4;                // Wall thickness (mm)

/* [2x Flat-Printed Anti-Sag L-Brackets (M3 GPU <-> M4 Fan)] */
bracket_thick = 4.0;       // Thickness of L-brackets (mm)
bracket_w = 14.0;          // Width of L-bracket arms (mm)
gpu_leg_len = 42.0;        // Length toward GPU anti-sag M3 holes (mm)
fan_leg_len = 32.0;        // Length along fan frame M4 holes (mm)
m3_slot_d = 3.4;           // M3 screw clearance (mm)

$fn = 64;

module rounded_rect_2d(w, h, r) {
    r_c = min(r, min(w, h) / 2 - 0.01);
    offset(r = r_c)
        square([w - 2 * r_c, h - 2 * r_c], center = true);
}

module fan_plate_and_baffle() {
    difference() {
        linear_extrude(height = plate_thick)
            rounded_rect_2d(fan_size, fan_size, 6.0);
        translate([0, 0, -0.5])
            cylinder(h = plate_thick + 1.0, d = fan_bore_d);
        for (sx = [-1, 1], sy = [-1, 1]) {
            translate([sx * fan_hole_spacing / 2, sy * fan_hole_spacing / 2, -0.5])
                cylinder(h = plate_thick + 1.0, d = fan_hole_d);
        }
    }

    // Focused lofted micro-baffle (Ø114mm -> 110x45mm)
    z0 = plate_thick;
    z1 = plate_thick + baffle_depth;
    difference() {
        hull() {
            translate([0, 0, z0])
                linear_extrude(height = 0.2)
                    circle(d = fan_bore_d + 2 * wall);
            translate([0, 0, z1])
                linear_extrude(height = 0.2)
                    rounded_rect_2d(outlet_w, outlet_h, outlet_r);
        }
        hull() {
            translate([0, 0, z0 - 0.2])
                linear_extrude(height = 0.2)
                    circle(d = fan_bore_d);
            translate([0, 0, z1 + 0.2])
                linear_extrude(height = 0.2)
                    rounded_rect_2d(outlet_w - 2 * wall, outlet_h - 2 * wall, max(1.0, outlet_r - wall));
        }
    }
}

module l_bracket() {
    difference() {
        union() {
            translate([gpu_leg_len / 2, bracket_w / 2, bracket_thick / 2])
                cube([gpu_leg_len, bracket_w, bracket_thick], center = true);
            translate([bracket_w / 2, fan_leg_len / 2, bracket_thick / 2])
                cube([bracket_w, fan_leg_len, bracket_thick], center = true);
        }
        // M3 adjustment slot for GPU anti-sag screw
        hull() {
            translate([16.0, bracket_w / 2, -0.5])
                cylinder(h = bracket_thick + 1.0, d = m3_slot_d);
            translate([gpu_leg_len - 5.0, bracket_w / 2, -0.5])
                cylinder(h = bracket_thick + 1.0, d = m3_slot_d);
        }
        // M4 adjustment slot for fan mounting screw
        hull() {
            translate([bracket_w / 2, 16.0, -0.5])
                cylinder(h = bracket_thick + 1.0, d = fan_hole_d);
            translate([bracket_w / 2, fan_leg_len - 5.0, -0.5])
                cylinder(h = bracket_thick + 1.0, d = fan_hole_d);
        }
    }
}

// Print layout: fan shroud + 2 adjustable L-brackets side by side
union() {
    fan_plate_and_baffle();
    translate([fan_size / 2 + 12.0, -fan_size / 2, 0])
        l_bracket();
    translate([fan_size / 2 + 12.0, 10.0, 0])
        l_bracket();
}
