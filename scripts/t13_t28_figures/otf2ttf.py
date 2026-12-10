"""Convert the CFF outlines of an OpenType font to TrueType outlines, so that PDF viewers and checkers see a plain
TrueType font (matplotlib embeds CFF fonts in a way some checkers flag). Outlines are approximated to 1/1000 em."""
import sys
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

src, dst, family = sys.argv[1], sys.argv[2], sys.argv[3]
font = TTFont(src, recalcTimestamp=False)   # keep the timestamps of the source font
glyph_order = font.getGlyphOrder()
glyph_set = font.getGlyphSet()
glyf, loca = newTable("glyf"), newTable("loca")
glyf.glyphs, glyf.glyphOrder = {}, glyph_order
for name in glyph_order:
    pen = TTGlyphPen(glyph_set)
    glyph_set[name].draw(Cu2QuPen(pen, max_err=1.0, reverse_direction=True))
    glyf.glyphs[name] = pen.glyph()
font["glyf"], font["loca"] = glyf, loca
for tag in ("CFF ", "VORG"):
    if tag in font:
        del font[tag]
maxp = font["maxp"]
maxp.tableVersion = 0x00010000
for attr, val in (("maxZones", 1), ("maxTwilightPoints", 0), ("maxStorage", 0), ("maxFunctionDefs", 0), ("maxInstructionDefs", 0),
                  ("maxStackElements", 0), ("maxSizeOfInstructions", 0), ("maxComponentElements", 0), ("maxPoints", 0),
                  ("maxContours", 0), ("maxCompositePoints", 0), ("maxCompositeContours", 0), ("maxComponentDepth", 0)):
    setattr(maxp, attr, val)
font["head"].indexToLocFormat = 0
post = font["post"]
post.formatType = 2.0
post.extraNames, post.mapping, post.glyphOrder = [], {}, glyph_order
font.sfntVersion = "\x00\x01\x00\x00"
old = None
for rec in font["name"].names:
    if rec.nameID in (1, 16):
        old = rec.toUnicode()
for rec in font["name"].names:
    if rec.nameID in (1, 4, 6, 16):
        txt = rec.toUnicode().replace("TeX Gyre Termes", family).replace("TeXGyreTermes", family.replace(" ", ""))
        rec.string = txt
font.save(dst)
print("wrote", dst)
