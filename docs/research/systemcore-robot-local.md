# Multiple SystemCores and `robot.local`

## Short answer

The concern is name ambiguity on one local network, not FMS enable/disable itself. The current SystemCore quick start uses `robot.local` as the controller's address. Because `.local` is link-local mDNS, two SystemCores using that same name on one broadcast domain cannot both remain uniquely addressable as `robot.local`; mDNS conflict handling makes one keep the name and the other choose another name, so software fixed to `robot.local` may reach only the winner. WPILib documents the same failure mode for identically named Axis cameras on a single-network offseason field.

An official-style FMS network prevents **cross-team** collisions: each team is isolated in its own VLAN, and the FMS server communicates enable/mode state to the Driver Station rather than directly to the robot. Therefore, adding proper team VLAN isolation makes this less of a problem, not more. A flat offseason/practice network containing multiple teams' robots would still have the conflict.

The edge case remains inside a single team's network/VLAN. If two SystemCores are on the same robot network, give them distinct hostnames and addresses, and reserve the documented `10.TE.AM.2` controller identity for the primary SystemCore. Separate robot networks may reuse `robot.local` because mDNS is link-local.

## Suggested reply

> The concern was multiple SystemCores on the same local network all using the default `robot.local` mDNS name. In that case, `robot.local` is no longer a unique way to select one unit—one will win the name (or the other will be renamed), so a browser or tool could reach only one/the wrong one. This is not inherently an FMS-enable problem: FMS sends match state to the Driver Station, and the Driver Station talks to the robot. On an official-style field, each team is isolated in its own VLAN, so different teams' `robot.local` names do not collide. If our FMS work uses one flat network for several robots, then yes, it becomes an issue; if we implement the normal per-team VLAN isolation, it should not. Multiple SystemCores within the same team's VLAN would still need unique hostnames/IPs.

## Primary sources

- [WPILib SystemCore testing quick start](https://github.com/wpilibsuite/SystemcoreTesting#accessing-the-web-interface-and-setting-your-team-number) uses `http://robot.local` for the SystemCore web interface.
- [RFC 6762, Multicast DNS](https://www.rfc-editor.org/rfc/rfc6762.html#section-9) defines probing/conflict handling for unique names; [section 14](https://www.rfc-editor.org/rfc/rfc6762.html#section-14) describes `.local` names per active link/interface.
- [WPILib: Axis Camera at Single Network Events](https://docs.wpilib.org/en/2020/docs/software/vision-processing/introduction/using-the-axis-camera-at-single-network-events.html) states that identical `.local` names do not conflict across official team VLANs but do conflict on a single shared offseason network.
- [FIRST FMS Whitepaper](https://s3.amazonaws.com/screensteps_live/exported/Wpilib/2078/103933/FMS_Whitepaper.pdf?1546723458=), pp. 5 and 8–10, documents per-team VLAN isolation and that FMS communicates state to the Driver Station, which then controls the robot.
- [WPILib IP Configurations](https://docs.wpilib.org/en/latest/docs/networking/networking-introduction/ip-configurations.html) documents the SystemCore as `10.TE.AM.2` on field, pit, and home robot networks.
