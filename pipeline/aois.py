S=3391/2000
A=[ # name, group, x0,y0,x1,y1 in 2000-wide display coords
("Overhead instrument strip","Instruments",876,145,1087,213),
("Compass repeater (ceiling)","Instruments",918,0,1032,82),
("Port radar","Navigation displays",623,383,732,469),
("ECDIS","Navigation displays",755,378,872,466),
("Central conning display","Navigation displays",920,380,1054,467),
("Starboard radar","Navigation displays",1101,368,1224,460),
("Alarm / indicator panel","Alarm & controls",1240,376,1352,424),
("Forward window (centre)","Outside view",786,220,1184,362),
("Forward window (port)","Outside view",626,230,778,374),
("Forward window (stbd)","Outside view",1192,218,1340,372),
("Port side windows","Outside view",0,236,622,540),
("Starboard side windows","Outside view",1345,196,2000,560),
("Steering & propulsion console","Alarm & controls",822,488,1230,672),
("Port desk (keyboard / VHF)","Alarm & controls",495,472,822,545),
("Starboard desk","Alarm & controls",1230,455,1488,522),
("Helm wheel","Alarm & controls",878,712,1108,802),
]
AOIS=[dict(name=n,group=g,x0=round(a*S),y0=round(b*S),x1=round(c*S),y1=round(d*S)) for n,g,a,b,c,d in A]
