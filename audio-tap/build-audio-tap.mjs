#!/usr/bin/env node
// Builds audio-tap/LiveEar_Audio_Tap.amxd — a transparent Max for Live Audio Effect
// that passes stereo audio straight through (plugin~ -> plugout~) while tapping it
// into sfrecord~ 2 controlled by tap-server.mjs on http://127.0.0.1:3351.

import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const templateAmxdPath = join(
  here,
  "../max-for-live-device/plugin-host/PPal Plug-in Effect.amxd",
);
const outAmxdPath = join(here, "LiveEar_Audio_Tap.amxd");

// Reuse the exact 32-byte Audio Effect ('aaaa') header & project metadata block
// verified to load cleanly in Ableton Live 12 without crashing.
const templateBuf = readFileSync(templateAmxdPath);
const header = Buffer.from(templateBuf.subarray(0, 32));
const templateJson = JSON.parse(
  templateBuf.subarray(32).toString("utf8").replace(/\0+$/, ""),
);

const patcher = {
  patcher: {
    fileversion: templateJson.patcher.fileversion,
    appversion: templateJson.patcher.appversion,
    classnamespace: "box",
    rect: [120.0, 120.0, 560.0, 340.0],
    openrect: [0.0, 0.0, 210.0, 169.0],
    openinpresentation: 1,
    default_fontsize: 11.0,
    default_fontname: "Ableton Sans Medium",
    gridsize: [15.0, 15.0],
    dependency_cache: [],
    latency: 0,
    is_mpe: 0,
    minimum_live_version: "12.0.0",
    minimum_max_version: "8.6.0",
    boxes: [
      {
        box: {
          id: "plugin_in",
          maxclass: "newobj",
          numinlets: 2,
          numoutlets: 2,
          outlettype: ["signal", "signal"],
          patching_rect: [40.0, 30.0, 56.0, 22.0],
          text: "plugin~",
        },
      },
      {
        box: {
          id: "plug_out",
          maxclass: "newobj",
          numinlets: 2,
          numoutlets: 2,
          outlettype: ["signal", "signal"],
          patching_rect: [40.0, 240.0, 62.0, 22.0],
          text: "plugout~",
        },
      },
      {
        box: {
          id: "sfrec",
          maxclass: "newobj",
          numinlets: 2,
          numoutlets: 1,
          outlettype: ["signal"],
          patching_rect: [140.0, 240.0, 74.0, 22.0],
          text: "sfrecord~ 2",
        },
      },
      {
        box: {
          id: "thisdev",
          maxclass: "newobj",
          numinlets: 1,
          numoutlets: 3,
          outlettype: ["bang", "int", "int"],
          patching_rect: [260.0, 30.0, 84.0, 22.0],
          text: "live.thisdevice",
        },
      },
      {
        box: {
          id: "start_msg",
          maxclass: "message",
          numinlets: 2,
          numoutlets: 1,
          outlettype: [""],
          patching_rect: [260.0, 70.0, 66.0, 22.0],
          presentation: 1,
          presentation_rect: [14.0, 118.0, 82.0, 22.0],
          text: "script start",
        },
      },
      {
        box: {
          id: "stop_msg",
          maxclass: "message",
          numinlets: 2,
          numoutlets: 1,
          outlettype: [""],
          patching_rect: [340.0, 70.0, 64.0, 22.0],
          presentation: 1,
          presentation_rect: [104.0, 118.0, 82.0, 22.0],
          text: "script stop",
        },
      },
      {
        box: {
          id: "node_tap",
          maxclass: "newobj",
          numinlets: 1,
          numoutlets: 2,
          outlettype: ["", ""],
          patching_rect: [260.0, 115.0, 235.0, 22.0],
          saved_object_attributes: {
            autostart: 1,
            defer: 0,
            node_bin_path: "",
            npm_bin_path: "",
            watch: 1,
          },
          text: "node.script ./tap-server.mjs @autostart 1 @watch 1",
          textfile: {
            filename: "tap-server.mjs",
            flags: 0,
            embed: 0,
            autowatch: 1,
          },
        },
      },
      {
        box: {
          id: "cmd_route",
          maxclass: "newobj",
          numinlets: 3,
          numoutlets: 3,
          outlettype: ["", "", ""],
          patching_rect: [260.0, 155.0, 112.0, 22.0],
          text: "route open record",
        },
      },
      {
        box: {
          id: "prep_open",
          maxclass: "newobj",
          numinlets: 1,
          numoutlets: 1,
          outlettype: [""],
          patching_rect: [260.0, 195.0, 82.0, 22.0],
          text: "prepend open",
        },
      },
      {
        box: {
          id: "rec_led",
          maxclass: "led",
          numinlets: 1,
          numoutlets: 1,
          outlettype: ["int"],
          patching_rect: [365.0, 195.0, 24.0, 24.0],
          presentation: 1,
          presentation_rect: [14.0, 74.0, 24.0, 24.0],
          oncolor: [0.95, 0.25, 0.25, 1.0],
        },
      },
      {
        box: {
          id: "title_lbl",
          maxclass: "comment",
          numinlets: 1,
          numoutlets: 0,
          patching_rect: [40.0, 290.0, 180.0, 20.0],
          presentation: 1,
          presentation_rect: [14.0, 14.0, 180.0, 22.0],
          fontsize: 13.0,
          fontface: 1,
          text: "LiveEar Audio Tap",
        },
      },
      {
        box: {
          id: "sub_lbl",
          maxclass: "comment",
          numinlets: 1,
          numoutlets: 0,
          patching_rect: [40.0, 310.0, 180.0, 30.0],
          presentation: 1,
          presentation_rect: [14.0, 38.0, 180.0, 30.0],
          fontsize: 10.0,
          text: "127.0.0.1:3351\nTransparent stereo tap",
        },
      },
      {
        box: {
          id: "rec_lbl",
          maxclass: "comment",
          numinlets: 1,
          numoutlets: 0,
          patching_rect: [400.0, 197.0, 100.0, 20.0],
          presentation: 1,
          presentation_rect: [44.0, 77.0, 140.0, 20.0],
          fontsize: 10.0,
          text: "Capturing WAV",
        },
      },
    ],
    lines: [
      // Transparent stereo audio pass-through: plugin~ -> plugout~
      { patchline: { source: ["plugin_in", 0], destination: ["plug_out", 0] } },
      { patchline: { source: ["plugin_in", 1], destination: ["plug_out", 1] } },
      // Stereo tap into sfrecord~ 2
      { patchline: { source: ["plugin_in", 0], destination: ["sfrec", 0] } },
      { patchline: { source: ["plugin_in", 1], destination: ["sfrec", 1] } },
      // Auto-start node.script when device loads
      { patchline: { source: ["thisdev", 0], destination: ["start_msg", 0] } },
      { patchline: { source: ["start_msg", 0], destination: ["node_tap", 0] } },
      { patchline: { source: ["stop_msg", 0], destination: ["node_tap", 0] } },
      // Route commands from tap-server.mjs -> sfrecord~ 2 + LED
      { patchline: { source: ["node_tap", 0], destination: ["cmd_route", 0] } },
      { patchline: { source: ["cmd_route", 0], destination: ["prep_open", 0] } },
      { patchline: { source: ["prep_open", 0], destination: ["sfrec", 0] } },
      { patchline: { source: ["cmd_route", 1], destination: ["sfrec", 0] } },
      { patchline: { source: ["cmd_route", 1], destination: ["rec_led", 0] } },
    ],
    project: templateJson.patcher.project,
    autosave: 0,
    parameters: {
      parameterbanks: {},
      inherited_shortname: 1,
    },
  },
};

const body = Buffer.from(`${JSON.stringify(patcher, null, 2)}\n\0`, "utf8");
header.writeUInt32LE(body.length, 28);
const amxd = Buffer.concat([header, body]);

writeFileSync(outAmxdPath, amxd);
console.log(`Built ${outAmxdPath} (${amxd.length} bytes)`);
