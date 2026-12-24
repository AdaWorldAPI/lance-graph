# The face is Anatomy's, and a class no longer has to be copied to be plugged

**Status:** done with OGAR #449 merged first. **PR:** #2463.

- **Measured:** adding a class in OGAR turned lance-graph red (`myth_face`,
  seen on #2462, which never used it), through
  `mirror_is_a_faithful_copy_of_ogar_codebook`. `OgarAuthority::activate`
  refused such a class as well (`MirrorDrift`, `mirror_id: None`), so it could
  not be plugged without a second PR here.
- **Changed:** the copied `myth_face` row and the Myth domain are gone. The
  comparison test and the plug check now refuse a WRONG row and accept an
  ABSENT one. The class is `face` (`0x0A05`) in OGAR and has no row here.
- **What is given up:** a class forgotten in the mirror is no longer reported.
  A consumer that reads only the mirror gets `None` for it, never another
  class; a consumer that links OGAR plugs it.
- **Open:** the mirror's other new rows (weather, CRM, chess, ...) stay. Whether
  the table shrinks to what mirror-only consumers use is not decided.
