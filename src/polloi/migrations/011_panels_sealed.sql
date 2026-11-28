-- A Panel is saved in one transaction: its panels row, then Personas 1 to `size` in order.
-- Once saved, no Persona is added, replaced, or removed, and the Panel is never removed.
-- REPLACE fires no delete trigger, so the insert triggers refuse it before it deletes.
CREATE TRIGGER panels_never_replaced BEFORE INSERT ON panels
WHEN EXISTS (SELECT 1 FROM panels WHERE name = NEW.name)
BEGIN
    SELECT RAISE(ABORT, 'a Panel never changes in place; draw a new one');
END;

CREATE TRIGGER panels_never_removed BEFORE DELETE ON panels
BEGIN
    SELECT RAISE(ABORT, 'a Panel never changes in place; draw a new one');
END;

CREATE TRIGGER personas_never_added BEFORE INSERT ON personas
WHEN NEW.persona > (SELECT size FROM panels WHERE name = NEW.panel)
    OR NEW.persona <= (SELECT MAX(persona) FROM personas WHERE panel = NEW.panel)
BEGIN
    SELECT RAISE(ABORT, 'a Panel never changes in place; draw a new one');
END;

CREATE TRIGGER personas_never_removed BEFORE DELETE ON personas
BEGIN
    SELECT RAISE(ABORT, 'a Panel never changes in place; draw a new one');
END;
