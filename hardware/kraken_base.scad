// Base for a KrakenSDR's five magnetic whip antennas, on a camera tripod.
//
// The antennas sit in a circle of `radius` (df.py / web.py --size, in metres: 0.1 for 100 mm),
// ANT0 to ANT4 clockwise seen from above, as the KrakenSDR guide has them. Cover the top with
// adhesive steel sheet so the magnets hold; a continuous sheet also serves as their ground
// plane. The rings and numbers on top show where each antenna goes: mark them on the sheet.
//
// The tripod screw (1/4"-20) goes into a captive hex nut, slid into the hub from the side.
//
// part = "whole": one piece, plate_d across (240 mm: needs a bed of about 250 mm or more).
// part = "front", "back", "splice": the same base in pieces, 240 x 145 and 240 x 95 mm. Print
//   "splice" twice; join with four M4 x 12 countersunk bolts and nuts.
// part = "view": everything as it goes together, for looking at; not for printing.
// Pieces are laid out for printing: antenna side down, on the bed.

part = "whole";

radius   = 100;    // antenna circle radius
magnet_d = 32;     // magnet base diameter of your antennas: measure and set
plate_d  = 240;    // the plate: at least 2 x radius + magnet_d + 8
plate_t  = 4;      // plate thickness
rib_h    = 8;      // stiffening ribs under the plate
rib_w    = 3;
hub_d    = 44;     // tripod hub
hub_h    = 14;     // below the plate
nut_af   = 11.4;   // 1/4"-20 hex nut is 7/16" (11.1 mm) across flats, plus clearance
nut_t    = 6.0;    // its thickness, 5.6 mm, plus clearance
screw_d  = 6.9;    // 1/4" screw clearance
floor_t  = 1.6;    // plastic under the nut: the tripod screw must reach through it
cut_y    = -25;    // where the split runs: clear of every antenna
m4_d     = 4.5;    // M4 clearance
m4_nut   = 7.4;    // M4 nut across flats, plus clearance
mark     = 0.6;    // depth of the engraved rings and numbers
$fn = 96;

function ant(k) = [radius * sin(72 * k), radius * cos(72 * k)];   // clockwise from ANT0 at +y
splices = [-45, 45];                                                // x of each splice bar
splice_len = 60;                                                    // along y, centred on cut_y
splice_w = 18;
splice_t = 6;

module plate2d() { circle(d = plate_d); }

// Engraved on top: a ring and number for each antenna, an arrow and notch at ANT0.
module marks() {
    for (k = [0 : 4]) translate(ant(k)) {
        difference() { circle(d = magnet_d + 1.6); circle(d = magnet_d); }
        // the number sits inward of the ring, upright when read from the centre
        rotate(-72 * k) translate([0, -magnet_d / 2 - 9])
            text(str(k), size = 8, font = "DejaVu Sans:style=Bold", halign = "center", valign = "center");
    }
    // ANT0 heading arrow, just outside its ring
    translate([0, radius + magnet_d / 2 + 4]) polygon([[-5, 0], [5, 0], [0, 7]]);
    translate([0, -12]) text("ANT0", size = 6, font = "DejaVu Sans:style=Bold", halign = "center", valign = "top");
    translate([0, -4]) polygon([[-3, 0], [3, 0], [0, 5]]);
}

module ribs() {
    // radial ribs between the antennas, and a ring under them
    for (k = [0 : 4]) rotate(-72 * k - 36)
        translate([-rib_w / 2, hub_d / 2 - 1]) square([rib_w, plate_d / 2 - hub_d / 2 - 4]);
    difference() { circle(r = radius + rib_w / 2); circle(r = radius - rib_w / 2); }
    difference() { circle(d = plate_d - 4); circle(d = plate_d - 4 - 2 * rib_w); }
}

module cable_tie_loops() {
    // under each antenna, near the rim: a bridge to tie its cable to
    for (k = [0 : 4]) rotate(-72 * k) translate([0, plate_d / 2 - 12, -6])
        difference() {
            translate([-7, -4, 0]) cube([14, 8, 6]);
            translate([-4.5, -5, 0]) cube([9, 10, 3.2]);
        }
}

module hub() {
    translate([0, 0, -hub_h]) cylinder(d = hub_d, h = hub_h);
}

module hub_holes() {
    // screw from below, nut slid in from the side (towards -x, between ANT3 and ANT4's ribs)
    translate([0, 0, -hub_h - 1]) cylinder(d = screw_d, h = hub_h + 1 - 1);
    translate([0, 0, -hub_h + floor_t]) {
        rotate(30) cylinder(d = nut_af / cos(30), h = nut_t, $fn = 6);
        translate([-hub_d, -nut_af / 2, 0]) cube([hub_d, nut_af, nut_t]);
    }
}

module splice_bolts(z0, h) {
    for (x = splices, dy = [-splice_len / 2 + 9, splice_len / 2 - 9])
        translate([x, cut_y + dy, z0]) cylinder(d = m4_d, h = h);
}

module base(split = false) {
    difference() {
        union() {
            linear_extrude(plate_t) plate2d();
            translate([0, 0, -rib_h]) linear_extrude(rib_h) intersection() {
                plate2d();
                difference() {
                    ribs();
                    if (split) for (x = splices)        // room for the splice bars
                        translate([x - splice_w / 2 - 1, cut_y - splice_len / 2 - 1]) square([splice_w + 2, splice_len + 2]);
                }
            }
            hub();
            cable_tie_loops();
        }
        hub_holes();
        translate([0, 0, plate_t - mark]) linear_extrude(mark + 1) marks();
        // alignment notch in the rim at ANT0
        translate([0, plate_d / 2 - 4.25, -rib_h - 1]) rotate(45) cube([6, 6, plate_t + rib_h + 2]);
        if (split) {
            splice_bolts(-rib_h - 1, plate_t + rib_h + 2);
            // countersink the bolt heads so the steel sheet lies flat
            for (x = splices, dy = [-splice_len / 2 + 9, splice_len / 2 - 9])
                translate([x, cut_y + dy, plate_t - 2.4]) cylinder(d1 = m4_d, d2 = 9, h = 2.41);
        }
    }
}

module splice() {
    difference() {
        translate([-splice_w / 2, -splice_len / 2, 0]) cube([splice_w, splice_len, splice_t]);
        for (dy = [-splice_len / 2 + 9, splice_len / 2 - 9]) translate([0, dy, 0]) {
            translate([0, 0, -1]) cylinder(d = m4_d, h = splice_t + 2);
            translate([0, 0, -1]) rotate(30) cylinder(d = m4_nut / cos(30), h = 3.6, $fn = 6);
        }
    }
}

module front() { intersection() { base(true); translate([-plate_d, cut_y, -50]) cube([2 * plate_d, plate_d, 100]); } }
module back()  { intersection() { base(true); translate([-plate_d, cut_y - plate_d, -50]) cube([2 * plate_d, plate_d, 100]); } }

// antenna side down for printing: flipped over the x axis, top face on the bed
module for_print() { translate([0, 0, plate_t]) rotate([180, 0, 0]) children(); }

if (part == "whole") for_print() base();
if (part == "front") for_print() translate([0, -(plate_d / 2 + cut_y) / 2, 0]) front();
if (part == "back")  for_print() translate([0, (plate_d / 2 - cut_y) / 2, 0]) back();
if (part == "splice") splice();
if (part == "view") {
    base(true);
    for (x = splices) translate([x, cut_y, -splice_t]) color("orange") splice();
}
