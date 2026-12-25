// Parametric 120mm Fan-to-Dual-GPU Airflow Duct & Anti-Recirculation Nozzle
// Recommended material: PETG, ASA, or ABS (DO NOT use PLA near 55-65 C GPU exhaust)
// Print orientation: Flange flat on the build plate (no supports required).

/* [Fan Flange (120mm Standard)] */
fan_size = 120.0;          // Outer square size (mm)
fan_hole_spacing = 105.0;  // Standard 120mm mounting hole pitch (mm)
fan_hole_d = 4.5;          // M4 clearance hole diameter (mm)
fan_bore_d = 115.0;        // Inner circular airflow opening (mm)
flange_thick = 4.0;        // Flange thickness (mm)
corner_r = 6.0;            // Outer corner radius (mm)

/* [Nozzle / Slot Outlet] */
duct_length = 85.0;        // Total height from flange base to outlet tip (mm)
outlet_w = 155.0;          // Nozzle outer width spanning the GPU gap (mm)
outlet_h = 24.0;           // Nozzle outer height aiming at the inter-GPU gap (mm)
outlet_r = 4.0;            // Corner radius of outlet nozzle (mm)
outlet_offset_y = 0.0;     // Shift nozzle Y-center if needed to align with GPU slot (mm)
outlet_lip = 12.0;         // Straight extension at the outlet to focus static pressure (mm)

/* [Structure & Baffle] */
wall = 2.4;                // Wall thickness (multiple of 0.4mm/0.6mm nozzle)
add_center_vane = true;    // Add internal flow-straightening vane inside the nozzle

$fn = 64;

module rounded_rect_2d(w, h, r) {
    r_clamped = min(r, min(w, h) / 2 - 0.01);
    offset(r = r_clamped)
        square([w - 2 * r_clamped, h - 2 * r_clamped], center = true);
}

module fan_flange() {
    difference() {
        linear_extrude(height = flange_thick)
            rounded_rect_2d(fan_size, fan_size, corner_r);

        // Main circular bore
        translate([0, 0, -0.5])
            cylinder(h = flange_thick + 1.0, d = fan_bore_d);

        // 4x M4 mounting holes
        for (sx = [-1, 1], sy = [-1, 1]) {
            translate([sx * fan_hole_spacing / 2, sy * fan_hole_spacing / 2, -0.5])
                cylinder(h = flange_thick + 1.0, d = fan_hole_d);
        }
    }
}

module duct_shell() {
    transition_h = duct_length - flange_thick - outlet_lip;
    z0 = flange_thick;
    z1 = z0 + transition_h;

    difference() {
        union() {
            // Lofted outer transition
            hull() {
                translate([0, 0, z0])
                    linear_extrude(height = 0.1)
                        circle(d = fan_bore_d + 2 * wall);
                translate([0, outlet_offset_y, z1])
                    linear_extrude(height = 0.1)
                        rounded_rect_2d(outlet_w, outlet_h, outlet_r);
            }
            // Straight outlet tip
            translate([0, outlet_offset_y, z1])
                linear_extrude(height = outlet_lip)
                    rounded_rect_2d(outlet_w, outlet_h, outlet_r);
        }

        // Hollow inner passage
        hull() {
            translate([0, 0, z0 - 0.2])
                linear_extrude(height = 0.2)
                    circle(d = fan_bore_d);
            translate([0, outlet_offset_y, z1])
                linear_extrude(height = 0.2)
                    rounded_rect_2d(outlet_w - 2 * wall, outlet_h - 2 * wall, max(1.0, outlet_r - wall));
        }
        translate([0, outlet_offset_y, z1 - 0.1])
            linear_extrude(height = outlet_lip + 0.5)
                rounded_rect_2d(outlet_w - 2 * wall, outlet_h - 2 * wall, max(1.0, outlet_r - wall));
    }

    // Optional central straightening vane at the outlet
    if (add_center_vane) {
        translate([0, outlet_offset_y, z1])
            linear_extrude(height = outlet_lip)
                square([wall * 0.8, outlet_h - 2 * wall], center = true);
    }
}

// Assembly
union() {
    fan_flange();
    duct_shell();
}
